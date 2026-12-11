"""
model_pdt.py
============
海上多模通信 TA-PDT 项目 —— 核心模型模块

【Task-Aware Prompt Decision Transformer (TA-PDT)】

本文件实现论文的主角模型，包含以下三个创新点：

【创新点1：Task-Aware Prompting Mechanism】
  在每条轨迹输入序列的最前端插入可学习的 Task Token（业务提示词）。
  这使得同一个模型可以感知当前业务类型（视频流/语音通话/...），
  通过 Self-Attention 动态调整对不同网络特征的注意力权重。

  输入序列结构：
    [Task_Token | RTG_1, State_1, Act_1 | RTG_2, State_2, Act_2 | ...]
    ↑ 创新点1     ↑ 每个时间步占 3 个 token，共 seq_len × 3 + 1 个 token

【创新点2：Physics-Informed Heterogeneous Feature Embedding】
  状态编码器使用 embed.py 中的 PhysicsInformedEmbedding，
  而非普通的单层 Linear。

【创新点3：Trajectory Filtering】
  在数据集层面（dataset.py）已处理，模型本身无需额外修改。

模型架构：
  PhysicsInformedEmbedding  ←── state
  nn.Embedding(num_tasks)   ←── task_id
  nn.Linear(1 → hidden_dim) ←── RTG
  nn.Embedding(num_actions) ←── action
  ↓  以上拼接为 Transformer 输入序列
  GPT-2 / nn.TransformerDecoder (因果注意力)
  ↓
  Action Head: Linear(hidden_dim → num_actions)
  ↓
  CrossEntropyLoss

参考论文：
  - Decision Transformer (Chen et al., NeurIPS 2021)
  - Prompting Decision Transformer (Xu et al., ICML 2022)
  - Decision Transformers for Wireless Communications (Zhang et al., arXiv 2024)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from embed import PhysicsInformedEmbedding

# 动作数量 & 业务类型数量（与 dataset.py 保持一致）
NUM_ACTIONS = 5
NUM_TASKS   = 5


# ============================================================
# 辅助模块：位置编码
# ============================================================

class PositionalEncoding(nn.Module):
    """
    可学习的位置编码（区别于固定 sin/cos，可学习效果在短序列上更好）。
    max_len 设为总 token 数上限（seq_len × 3 + 1）。
    """
    def __init__(self, hidden_dim: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.pe = nn.Embedding(max_len, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_tokens, hidden_dim)"""
        positions = torch.arange(x.size(1), device=x.device)
        return self.dropout(x + self.pe(positions))


# ============================================================
# 主模型
# ============================================================

class TAPDT(nn.Module):
    """
    Task-Aware Prompt Decision Transformer (TA-PDT)

    参数:
      hidden_dim      : Transformer 隐层维度（默认 256）
      num_layers      : Transformer 层数（默认 6）
      num_heads       : 自注意力头数（默认 8）
      ffn_dim         : Feed-Forward 中间层维度（默认 1024）
      seq_len         : 决策序列长度（context window，默认 20）
      dropout         : Dropout 比率（默认 0.1）
      max_rtg         : RTG 归一化上限（用于 clip，默认 1000.0）
    """

    def __init__(self,
                 hidden_dim: int   = 256,
                 num_layers: int   = 6,
                 num_heads:  int   = 8,
                 ffn_dim:    int   = 1024,
                 seq_len:    int   = 20,
                 dropout:    float = 0.1,
                 max_rtg:    float = 1000.0):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads  = num_heads
        self.seq_len    = seq_len
        self.max_rtg    = max_rtg

        # ─── 嵌入层 ───────────────────────────────────────────

        # 【创新点2】物理感知异构状态嵌入
        self.state_embed = PhysicsInformedEmbedding(
            hidden_dim=hidden_dim,
            env_out_dim=128,
            fast_out_dim=64,
            wide_out_dim=64,
            mlp_hidden_dim=64,
            dropout=dropout,
        )

        # 【创新点1】可学习的任务提示词嵌入
        # nn.Embedding(num_tasks=5, hidden_dim) 为每种业务学习一个专属向量
        self.task_embedding = nn.Embedding(NUM_TASKS, hidden_dim)

        # RTG 标量 → hidden_dim（先归一化再投影）
        self.rtg_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # 动作 → hidden_dim（用于历史动作编码；推理时最后一步动作未知）
        self.action_embed = nn.Embedding(NUM_ACTIONS + 1, hidden_dim,
                                         padding_idx=NUM_ACTIONS)  # NUM_ACTIONS 作为 padding

        # 位置编码：总 token 数 = 1(task) + seq_len × 3
        max_tokens = 1 + seq_len * 3
        self.pos_encoding = PositionalEncoding(hidden_dim, max_len=max_tokens, dropout=dropout)

        # ─── Transformer 主干（因果 GPT 风格）────────────────────

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,  # (batch, seq, feature)
            norm_first=True,   # Pre-LayerNorm（更稳定）
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim),
            enable_nested_tensor=False,
        )

        # ─── 输出头 ───────────────────────────────────────────
        # 仅在"State token"位置预测下一个动作（Decision Transformer 范式）
        self.action_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, NUM_ACTIONS),
        )

        # 参数初始化
        self._init_weights()

    def _init_weights(self):
        """Xavier 均匀初始化线性层，嵌入层正态初始化。"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def _build_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        构建因果（下三角）注意力掩码。
        保证每个 token 只能看到自身及之前的 token。
        返回: (seq_len, seq_len) bool 矩阵，True=屏蔽
        """
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        return mask

    def forward(self,
                task_ids: torch.Tensor,    # (batch,)          业务类型 ID
                states:   torch.Tensor,    # (batch, L, 9)     归一化状态序列
                actions:  torch.Tensor,    # (batch, L)        历史动作（最后一步可为 padding）
                rtg:      torch.Tensor,    # (batch, L, 1)     Return-to-Go 序列
                mask:     Optional[torch.Tensor] = None,  # (batch, L) 有效步掩码
                ) -> torch.Tensor:
        """
        前向传播（训练模式：输入完整序列，预测每步动作）。

        Token 序列结构（以 L=3 为例，共 1+3×3=10 个 token）：
          pos: 0        1      2      3      4      5      6      7      8      9
          tok: TaskTok  RTG_1  St_1   Act_1  RTG_2  St_2   Act_2  RTG_3  St_3  Act_3
                                ↑预测              ↑预测              ↑预测
        注意：只在 State_t 位置的输出预测 Action_t（causal：State_t 能看到之前全部历史）

        返回:
          action_logits : (batch, L, NUM_ACTIONS)  每步的动作 logits
        """
        B, L, _ = states.shape
        device   = states.device

        # ── 1. 计算各 token 的嵌入 ──────────────────────────────

        # RTG 归一化（clip 到 [-max_rtg, max_rtg] 后除以 max_rtg）
        rtg_normed = rtg.clamp(-self.max_rtg, self.max_rtg) / self.max_rtg  # (B, L, 1)
        rtg_emb    = self.rtg_embed(rtg_normed)                              # (B, L, D)

        # 状态嵌入（【创新点2】）
        state_emb  = self.state_embed(states)  # (B, L, D)

        # 动作嵌入（历史动作；最后一步推理时用 padding_idx）
        action_emb = self.action_embed(actions)  # (B, L, D)

        # 【创新点1】任务提示词嵌入：扩展为 (B, 1, D) 插入序列头部
        task_tok = self.task_embedding(task_ids).unsqueeze(1)  # (B, 1, D)

        # ── 2. 按时间步交错排列 token ──────────────────────────────
        # 每个时间步 t 对应 3 个 token: [RTG_t, State_t, Action_t]
        # 最终序列: [TaskTok, RTG_1, St_1, Act_1, RTG_2, St_2, Act_2, ...]
        #
        # 实现：将 (B, L, D) × 3 交错堆叠为 (B, 3L, D)，再拼接 TaskTok
        stacked = torch.stack([rtg_emb, state_emb, action_emb], dim=2)  # (B, L, 3, D)
        stacked = stacked.reshape(B, 3 * L, self.hidden_dim)             # (B, 3L, D)
        tokens  = torch.cat([task_tok, stacked], dim=1)                  # (B, 1+3L, D)

        # ── 3. 位置编码 ─────────────────────────────────────────
        tokens = self.pos_encoding(tokens)  # (B, 1+3L, D)

        # ── 4. 构建注意力掩码（因果 + padding） ───────────────────
        total_len = tokens.size(1)
        causal_mask = self._build_causal_mask(total_len, device)  # (total_len, total_len)

        # padding mask：False=有效 token，True=padding（PyTorch TransformerEncoder 约定）
        # task token 永远有效；时间步 token 按 mask 扩展
        if mask is not None:
            # mask: (B, L) → 扩展为 (B, 1+3L)
            # 每个时间步 t 对应 3 个 token，全部继承该步的 mask
            step_mask = ~mask.unsqueeze(2).expand(B, L, 3).reshape(B, 3 * L)  # True=padding
            task_valid = torch.zeros(B, 1, dtype=torch.bool, device=device)
            key_padding_mask = torch.cat([task_valid, step_mask], dim=1)  # (B, 1+3L)
        else:
            key_padding_mask = None

        # ── 5. Transformer 前向 ───────────────────────────────────
        out = self.transformer(
            tokens,
            mask=causal_mask,
            src_key_padding_mask=key_padding_mask,
        )  # (B, 1+3L, D)

        # ── 6. 提取 State token 位置的输出，预测动作 ──────────────
        # Token 序列中 State_t 的位置 = 1 + t*3 + 1 = 2 + t*3（0-indexed，跳过 TaskTok）
        # 即位置 2, 5, 8, 11, ...
        state_positions = torch.arange(L, device=device) * 3 + 2  # (L,)
        state_out = out[:, state_positions, :]  # (B, L, D)

        # 动作预测头
        action_logits = self.action_head(state_out)  # (B, L, NUM_ACTIONS)

        return action_logits

    @torch.no_grad()
    def predict_action(self,
                       task_id: torch.Tensor,   # (1,)
                       states:  torch.Tensor,   # (1, t, 9)  最近 t 步状态
                       actions: torch.Tensor,   # (1, t)     最近 t 步动作（最后一步填 NUM_ACTIONS）
                       rtg:     torch.Tensor,   # (1, t, 1)  RTG
                       ) -> int:
        """
        推理模式：给定当前上下文，返回当前时间步的最优动作索引。

        用法示例：
          action = model.predict_action(task_id, states[:, -seq_len:], ...)
        """
        self.eval()
        logits = self.forward(task_id, states, actions, rtg)  # (1, t, 5)
        pred   = logits[0, -1, :].argmax(dim=-1).item()        # 取最后一步
        return int(pred)

    def compute_loss(self,
                     task_ids:  torch.Tensor,  # (B,)
                     states:    torch.Tensor,  # (B, L, 9)
                     actions:   torch.Tensor,  # (B, L)
                     rtg:       torch.Tensor,  # (B, L, 1)
                     mask:      torch.Tensor,  # (B, L) 有效步掩码
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算训练损失（交叉熵，仅在有效时间步上计算）。

        返回:
          loss     : 标量损失
          accuracy : 有效步预测准确率
        """
        # 构建"历史动作"序列：将真实动作右移一位（t 时刻的输入是 t-1 时刻的动作）
        # 第一步无历史动作，用 padding_idx 填充
        padding = torch.full((actions.size(0), 1), NUM_ACTIONS,
                             dtype=torch.long, device=actions.device)
        actions_input = torch.cat([padding, actions[:, :-1]], dim=1)  # (B, L)

        # 前向传播
        logits = self.forward(task_ids, states, actions_input, rtg, mask)  # (B, L, 5)

        # 只在有效时间步上计算 Loss
        valid_logits  = logits[mask]   # (N_valid, 5)
        valid_targets = actions[mask]  # (N_valid,)

        # ── 【Route 2 核心修复】类别加权损失 ─────────────────
        # 问题：SAT_GEO 仅占 ~4% 数据，裸 cross_entropy 导致模型
        #       永远不选它（"永不选 GEO 代价极小"），策略退化。
        # 修复：逆频率加权，使少数类获得与多数类相同的总权重。
        #       clamp(max=10.0) 防止极端小类主导训练。
        counts = torch.bincount(valid_targets, minlength=NUM_ACTIONS).float()
        class_w = (counts.sum() / (NUM_ACTIONS * counts.clamp(min=1.0))).clamp(max=10.0)
        loss = F.cross_entropy(valid_logits, valid_targets, weight=class_w.to(valid_logits.device))

        with torch.no_grad():
            preds    = valid_logits.argmax(dim=-1)
            accuracy = (preds == valid_targets).float().mean()

        return loss, accuracy


# ============================================================
# 模型尺寸查询
# ============================================================

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================
# 单元测试
# ============================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    B, L = 4, 20

    model = TAPDT(hidden_dim=256, num_layers=6, num_heads=8, seq_len=L)
    print(f"TA-PDT 模型参数量: {count_parameters(model):,}")

    # 构造伪数据
    task_ids = torch.randint(0, NUM_TASKS, (B,))
    states   = torch.randn(B, L, 9)
    actions  = torch.randint(0, NUM_ACTIONS, (B, L))
    rtg      = torch.rand(B, L, 1) * 10
    mask     = torch.ones(B, L, dtype=torch.bool)
    mask[:, :3] = False  # 模拟前3步是padding

    # 前向传播
    logits = model(task_ids, states, actions, rtg, mask)
    print(f"输出 logits 形状: {logits.shape}")  # (4, 20, 5)

    # 计算损失
    loss, acc = model.compute_loss(task_ids, states, actions, rtg, mask)
    print(f"Loss: {loss.item():.4f}  Accuracy: {acc.item():.4f}")

    # 测试推理
    action = model.predict_action(
        task_id=task_ids[:1],
        states=states[:1, :5],
        actions=torch.cat([actions[:1, :4],
                           torch.full((1, 1), NUM_ACTIONS, dtype=torch.long)], dim=1),
        rtg=rtg[:1, :5],
    )
    print(f"推理动作: {action} -> {['LTE','LEO','GEO','LoRa','VHF'][action]}")
