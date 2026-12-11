"""
quick_check.py
==============
TA-PDT 项目快速健壮性检验脚本

运行方式（在 TA_PDT/ 目录下，已激活虚拟环境）:
  python quick_check.py training_data.csv

检验项目：
  1. dataset 构建：验证 action padding 值正确（必须是 NUM_ACTIONS=5，而非 0）
  2. mask 与 padding 一致性：padding 步的 mask 必须为 False
  3. 动作范围合法性：所有非 padding 动作必须在 [0, NUM_ACTIONS-1]
  4. TAPDT 前向 + loss 可运行：不出现 shape 错误或 NaN
  5. RTG 单调性：每条轨迹的 RTG 应从大到小（t+1 的 RTG <= t 的 RTG）
  6. 归一化统计量：检验 stats 中无 std=0 的特征（防止除零）
  7. 模型推理接口：predict_action 返回合法动作索引
"""

import sys
import numpy as np
import torch

# ─── 颜色输出（兼容无颜色终端）────────────────────────────

def ok(msg):   print(f"  ✅ PASS  {msg}")
def fail(msg): print(f"  ❌ FAIL  {msg}"); sys.exit(1)
def warn(msg): print(f"  ⚠️  WARN  {msg}")
def section(msg): print(f"\n{'='*55}\n  {msg}\n{'='*55}")


# ─── 参数 ──────────────────────────────────────────────────

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else 'training_data.csv'
SEQ_LEN  = 8    # 小窗口，快速检验


# ============================================================
# 1. 数据集构建检验
# ============================================================

section("1. 数据集构建")

from dataset import build_dataset, get_dataloaders, NUM_ACTIONS, NUM_TASKS

try:
    train_ds, val_ds, stats = build_dataset(
        csv_path=CSV_PATH,
        seq_len=SEQ_LEN,
        filter_strategy='top_pct',
        top_pct=0.8,
        val_ratio=0.2,
    )
    ok(f"build_dataset 成功: 训练={len(train_ds)} 样本, 验证={len(val_ds)} 样本")
except Exception as e:
    fail(f"build_dataset 抛出异常: {e}")

# 归一化统计量检查
zero_std_cols = [col for col, s in stats.items() if s['std'] < 1e-6]
if zero_std_cols:
    warn(f"以下特征 std ≈ 0（已自动修正为 1.0 防止除零）: {zero_std_cols}")
else:
    ok("所有特征 std > 0，归一化统计量正常")


# ============================================================
# 2. DataLoader 批次检验
# ============================================================

section("2. DataLoader 批次结构")

try:
    train_loader, val_loader = get_dataloaders(train_ds, val_ds, batch_size=4)
    batch = next(iter(train_loader))
    ok(f"DataLoader 批次键: {list(batch.keys())}")
except Exception as e:
    fail(f"DataLoader 构建/迭代失败: {e}")

# 形状检查
expected_shapes = {
    'task_id': (4,),
    'states':  (4, SEQ_LEN, 9),
    'actions': (4, SEQ_LEN),
    'rtg':     (4, SEQ_LEN, 1),
    'mask':    (4, SEQ_LEN),
}
for key, exp_shape in expected_shapes.items():
    got = tuple(batch[key].shape)
    if got == exp_shape:
        ok(f"{key}: shape {got}")
    else:
        fail(f"{key}: 期望 {exp_shape}，实际 {got}")


# ============================================================
# 3. Action Padding 正确性（核心 Bug 修复验证）
# ============================================================

section("3. Action Padding 正确性（必须修复的 Bug）")

actions_np = batch['actions'].numpy()  # (B, L)
mask_np    = batch['mask'].numpy()     # (B, L)

# 3a. padding 位置的动作必须是 NUM_ACTIONS（=5），而不是 0
pad_positions = ~mask_np  # True = padding 位
if pad_positions.any():
    pad_actions = actions_np[pad_positions]
    wrong = pad_actions[pad_actions != NUM_ACTIONS]
    if len(wrong) > 0:
        fail(
            f"padding 位置出现非法动作值 {np.unique(wrong)}（应全为 {NUM_ACTIONS}）。"
            f"这是 Bug：padding 被当作 LTE 动作（0）污染训练！"
        )
    else:
        ok(f"所有 {pad_positions.sum()} 个 padding 位置的动作值 = {NUM_ACTIONS}（正确）")
else:
    ok("本批次无 padding（序列已全填充）")

# 3b. 有效位置的动作必须在 [0, NUM_ACTIONS-1]
valid_actions = actions_np[mask_np]
if not np.all((valid_actions >= 0) & (valid_actions < NUM_ACTIONS)):
    bad = valid_actions[(valid_actions < 0) | (valid_actions >= NUM_ACTIONS)]
    fail(f"有效位置出现非法动作值: {np.unique(bad)}")
else:
    ok(f"所有 {mask_np.sum()} 个有效动作值在 [0, {NUM_ACTIONS-1}]")

# 3c. mask 语义：padding 位置 mask=False，有效位置 mask=True
# 找一个有 padding 的样本检验
found_padded = False
for b in range(actions_np.shape[0]):
    if (~mask_np[b]).any() and mask_np[b].any():
        pad_idx   = np.where(~mask_np[b])[0]
        valid_idx = np.where(mask_np[b])[0]
        # padding 在左，valid 在右
        if pad_idx[-1] < valid_idx[0]:
            ok(f"样本 {b}: padding 在左 ({len(pad_idx)} 步), 有效在右 ({len(valid_idx)} 步)，mask 正确")
        else:
            fail(f"样本 {b}: padding/valid 位置顺序异常")
        found_padded = True
        break
if not found_padded:
    ok("本批次所有样本长度 >= seq_len（无 padding，跳过此子检验）")


# ============================================================
# 4. RTG 单调性检验
# ============================================================

section("4. RTG 单调性（应从大到小）")

rtg_np = batch['rtg'].numpy()  # (B, L, 1)
for b in range(rtg_np.shape[0]):
    valid_mask = mask_np[b]
    rtg_valid  = rtg_np[b, valid_mask, 0]
    if len(rtg_valid) >= 2:
        diffs = np.diff(rtg_valid)
        if np.all(diffs <= 1e-4):  # 允许小的数值误差
            ok(f"样本 {b}: RTG 单调递减（{rtg_valid[0]:.3f} → {rtg_valid[-1]:.3f}）")
        else:
            warn(f"样本 {b}: RTG 出现上升（max_diff={diffs.max():.4f}），"
                 f"可能是负奖励轨迹，需检查奖励函数")
        break


# ============================================================
# 5. TAPDT 前向传播 + Loss 检验
# ============================================================

section("5. TAPDT 前向传播 & 损失计算")

from model_pdt import TAPDT

try:
    model = TAPDT(
        hidden_dim=128,   # 小尺寸，快速检验
        num_layers=2,
        num_heads=4,
        ffn_dim=256,
        seq_len=SEQ_LEN,
        dropout=0.1,
    )
    ok(f"TAPDT 实例化成功，参数量: {sum(p.numel() for p in model.parameters()):,}")
except Exception as e:
    fail(f"TAPDT 实例化失败: {e}")

try:
    loss, acc = model.compute_loss(
        task_ids=batch['task_id'],
        states=batch['states'],
        actions=batch['actions'],
        rtg=batch['rtg'],
        mask=batch['mask'],
    )
    ok(f"compute_loss 成功: loss={loss.item():.4f}, acc={acc.item():.4f}")
except Exception as e:
    fail(f"compute_loss 抛出异常: {e}")

# 检验 loss 非 NaN/Inf
if torch.isnan(loss) or torch.isinf(loss):
    fail(f"Loss 为 NaN 或 Inf！请检查 RTG 归一化（max_rtg）设置")
else:
    ok("Loss 值有限（非 NaN/Inf）")

# 反向传播检验
try:
    loss.backward()
    ok("loss.backward() 成功（梯度可计算）")
    # 检查是否有 NaN 梯度
    nan_grads = [n for n, p in model.named_parameters()
                 if p.grad is not None and torch.isnan(p.grad).any()]
    if nan_grads:
        warn(f"以下参数出现 NaN 梯度: {nan_grads[:3]}（请调小学习率）")
    else:
        ok("所有梯度均非 NaN")
except Exception as e:
    fail(f"反向传播失败: {e}")


# ============================================================
# 6. TAPDT 推理接口检验
# ============================================================

section("6. TAPDT 推理接口 (predict_action)")

model.eval()
try:
    pred_action = model.predict_action(
        task_id=batch['task_id'][:1],
        states=batch['states'][:1],
        actions=batch['actions'][:1],
        rtg=batch['rtg'][:1],
    )
    network_names = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
    if 0 <= pred_action < NUM_ACTIONS:
        ok(f"predict_action 返回: {pred_action} → {network_names[pred_action]}")
    else:
        fail(f"predict_action 返回非法动作索引: {pred_action}")
except Exception as e:
    fail(f"predict_action 抛出异常: {e}")


# ============================================================
# 7. task_id 形状检验（DataLoader 堆叠后应为 (B,)）
# ============================================================

section("7. task_id 张量形状")

task_id_shape = tuple(batch['task_id'].shape)
if task_id_shape == (4,):
    ok(f"task_id shape = {task_id_shape}（正确：DataLoader 自动堆叠为 (B,)）")
else:
    warn(f"task_id shape = {task_id_shape}（期望 (4,)，请检查 __getitem__ 返回）")

all_valid = (batch['task_id'] >= 0) & (batch['task_id'] < NUM_TASKS)
if all_valid.all():
    ok(f"所有 task_id 在 [0, {NUM_TASKS-1}]")
else:
    fail(f"出现非法 task_id: {batch['task_id']}")


# ============================================================
# 最终汇总
# ============================================================

print("\n" + "=" * 55)
print("  🎉 全部检验通过！项目 pipeline 可正常运行。")
print("=" * 55)
print(f"""
下一步：
  # 小规模训练（调试）
  python train.py --model tapdt --csv {CSV_PATH} --epochs 3 --batch_size 32 --seq_len 10

  # 正式训练（使用配置文件）
  python train.py --model tapdt --csv {CSV_PATH} --config configs/tapdt.yaml

  # 评估
  python eval.py --model tapdt --ckpt outputs/tapdt/tapdt_best.pth --csv {CSV_PATH}
""")
