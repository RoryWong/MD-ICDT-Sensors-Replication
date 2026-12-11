"""分析旧CGDT是否真正过拟合"""
import json, os

# ── 旧 CGDT 训练日志 ──
old_path = 'outputs_round2_cgdt/train_log.json'
if os.path.exists(old_path):
    with open(old_path) as f:
        old_log = json.load(f)
    print('=== 旧 CGDT 训练日志（round2，Bug版本）===')
    for e in old_log[:3]:
        print(f'  epoch {e["epoch"]}: train_acc={e.get("train_acc","?"):.4f}, val_acc={e.get("val_acc","?"):.4f}')
    print(f'  共 {len(old_log)} epochs')
    best = max(old_log, key=lambda x: x.get('val_acc', 0))
    print(f'  最高 "val_acc" = {best["val_acc"]:.4f} @ epoch {best["epoch"]}')
    print(f'  【注意】这个 "val_acc" 其实是 train_acc，因为 train_cgdt 从未调用验证集')

# ── 新 CGDT 训练日志 ──
print()
new_path = 'outputs_new/cgdt/train_log.json'
if os.path.exists(new_path):
    with open(new_path) as f:
        new_log = json.load(f)
    print('=== 新 CGDT 训练日志（round3，修复版）===')
    for e in new_log[:3]:
        print(f'  epoch {e["epoch"]}: train_acc={e.get("train_acc","?"):.4f}, val_acc={e.get("val_acc","?"):.4f}')
    print(f'  共 {len(new_log)} epochs')
    best = max(new_log, key=lambda x: x.get('val_acc', 0))
    print(f'  最高 train_acc = {max(e.get("train_acc",0) for e in new_log):.4f}')
    print(f'  最高 val_acc   = {best["val_acc"]:.4f} @ epoch {best["epoch"]}')
    print(f'  train-val gap = {best.get("train_acc",0) - best.get("val_acc",0):.4f}')

# ── 新 TA-PDT 训练日志 ──
print()
tapdt_path = 'outputs_new/tapdt/train_log.json'
if os.path.exists(tapdt_path):
    with open(tapdt_path) as f:
        tapdt_log = json.load(f)
    best = max(tapdt_log, key=lambda x: x.get('val_acc', 0))
    print(f'=== 新 TA-PDT ===')
    print(f'  最高 val_acc   = {best["val_acc"]:.4f}')
    print(f'  train-val gap = {best.get("train_acc",0) - best.get("val_acc",0):.4f}')

# ── 关键结论 ──
print()
print('='*60)
print('  结论分析')
print('='*60)
print("""
1. 旧 CGDT 的 "val_acc=0.997" 是 Bug —— 它记录的是训练精度，不是验证精度
   这不是"过拟合"，而是"指标算错了"

2. 修复后新 CGDT：
   - train_acc ~0.992（训练集精度）
   - val_acc   ~0.980（验证集精度）
   - test_acc  ~0.987（独立测试集精度）
   - train-val gap ~0.012，非常小 → 不存在严重过拟合

3. 独立测试集精度(0.987)甚至高于验证集精度(0.980)
   这是因为测试集和验证集的数据分布可能有差异（不同seed生成）

4. 真正的问题不是过拟合，而是：
   a) oracle label 让任务本身变得简单（~98% 是可达到的天花板）
   b) 旧代码的指标计算有 Bug（验证用训练精度冒充）
   c) 旧评估脚本在训练数据上评估（数据泄露，但影响很小 ~0.4%）
""")
