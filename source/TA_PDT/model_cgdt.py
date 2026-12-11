"""
model_cgdt.py
=============
海上多模通信 TA-PDT 项目 —— Critic-Guided Decision Transformer (CGDT)

【桥接/混合方案：CGDT】

动机：
  - 纯 DT（序列模仿）: 在高质量数据充足时表现好，但盲目模仿，无 Q 值估计能力。
  - 纯 CQL（Bellman法）: 在随机/噪声环境下更稳健，但不能利用长时序历史。
  - CGDT: 将两者结合 —— DT 负责序列建模与长期记忆，Critic 提供价值监督。

参考：
  "Critic-Guided Decision Transformer for Offline RL", AAAI 2024

两种融合模式（由 mode 参数控制）：

  模式 A —— 损失融合 (loss_fusion):
    total_loss = CE_loss(action_pred, action_gt)         # DT 序列损失
               + λ_critic × CriticLoss(state, action)   # Critic 价值对齐损失
    critic 估计当前状态的 V 值，并用 RTG 作为目标监督 critic。

  模式 B —— 条件化注入 (conditioning):
    将 critic 估计的 V(s_t) 作为额外 token（Value Token）注入到 Transformer 序列，
    让 DT 的 attention 可以直接"看到"价值估计，从而进行价值条件化预测。
    序列结构变为：[TaskTok, RTG_1, St_1, Val_1, Act_1, ...]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict

from embed import PhysicsInformedEmbedding
from model_pdt import TAPDT, NUM_ACTIONS, NUM_TASKS, PositionalEncoding

STATE_DIM = 9


# ============================================================
# 轻量 Critic 网络（Value Function）
# ============================================================

class CriticNetwork(nn.Module):
    """
    状态价值函数 V(s)，用于给 CGDT 提供价值监督。
    单头输出标量，使用与 TA-PDT 相同的 PhysicsInformedEmbedding。
    """

    def __init__(self, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.state_embed = PhysicsInformedEmbedding(
            hidden_dim=hidden_dim, dropout=dropout
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        states: (B, 9) 或 (B, L, 9)
        返回 V(s): (B, 1) 或 (B, L, 1)
        """
        emb = self.state_embed(states)  # (B, D) 或 (B, L, D)
        return self.value_head(emb)


# ============================================================
# CGDT 模型（模式 A：损失融合）
# ============================================================

class CGDT_LossFusion(nn.Module):
    """
    CGDT —— 损失融合模式。

    TA-PDT 骨干不变，在训练时额外计算 Critic 损失并加权融合。
    Critic 以 RTG 作为 V(s) 的监督目标（离线 RL 中的近似做法）。
    """

    def __init__(self,
                 hidden_dim:    int   = 256,
                 num_layers:    int   = 6,
                 num_heads:     int   = 8,
                 ffn_dim:       int   = 1024,
                 seq_len:       int   = 20,
                 dropout:       float = 0.1,
                 lambda_critic: float = 0.5):
        super().__init__()

        # TA-PDT 主干
        self.tapdt = TAPDT(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            seq_len=seq_len,
            dropout=dropout,
        )

        # 独立 Critic（不与 TA-PDT 共享参数，独立训练）
        self.critic = CriticNetwork(hidden_dim=hidden_dim, dropout=dropout)

        self.lambda_critic = lambda_critic

    def forward(self, task_ids, states, actions, rtg, mask=None):
        """与 TAPDT.forward 接口相同，直接代理"""
        return self.tapdt(task_ids, states, actions, rtg, mask)

    def compute_loss(self,
                     task_ids:  torch.Tensor,  # (B,)
                     states:    torch.Tensor,  # (B, L, 9)
                     actions:   torch.Tensor,  # (B, L)
                     rtg:       torch.Tensor,  # (B, L, 1)
                     mask:      torch.Tensor,  # (B, L)
                     ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        联合损失 = DT 行为克隆损失 + λ × Critic 价值对齐损失

        返回:
          total_loss : 标量
          metrics    : 各损失分量字典（供 TensorBoard 记录）
        """
        # ── DT 损失（行为克隆）───────────────────────────────
        dt_loss, accuracy = self.tapdt.compute_loss(task_ids, states, actions, rtg, mask)

        # ── Critic 损失（V(s) → RTG 作为近似目标）────────────
        # 对每一步状态预测价值，以 RTG 为监督
        v_pred   = self.critic(states)        # (B, L, 1)
        v_target = rtg.detach()               # (B, L, 1) 停止梯度传播到 RTG

        # 只在有效步上计算 critic 损失
        v_loss = F.mse_loss(v_pred[mask], v_target[mask])

        # ── 联合损失 ─────────────────────────────────────────
        total_loss = dt_loss + self.lambda_critic * v_loss

        metrics = {
            'cgdt/total_loss':   total_loss.item(),
            'cgdt/dt_loss':      dt_loss.item(),
            'cgdt/critic_loss':  v_loss.item(),
            'cgdt/accuracy':     accuracy.item(),
            'cgdt/v_pred_mean':  v_pred[mask].mean().item(),
        }

        return total_loss, metrics

    @torch.no_grad()
    def predict_action(self, task_id, states, actions, rtg) -> int:
        return self.tapdt.predict_action(task_id, states, actions, rtg)


# ============================================================
# CGDT 模型（模式 B：条件化注入）
# ============================================================

class CGDT_Conditioning(nn.Module):
    """
    CGDT —— 条件化注入模式。

    将 Critic 估计的 V(s_t) 作为额外的 Value Token 注入 Transformer 序列。
    序列结构：
      [TaskTok, RTG_1, St_1, Val_1, Act_1, RTG_2, St_2, Val_2, Act_2, ...]
                                ↑ 新增 Value Token

    每个时间步从 3 个 token 增加到 4 个 token。
    这使得 DT 的注意力可以直接"读到"Critic 的价值估计，
    从而在高价值状态下做出更激进的利用（exploitation）决策。
    """

    def __init__(self,
                 hidden_dim:    int   = 256,
                 num_layers:    int   = 6,
                 num_heads:     int   = 8,
                 ffn_dim:       int   = 1024,
                 seq_len:       int   = 20,
                 dropout:       float = 0.1,
                 lambda_critic: float = 0.5):
        super().__init__()

        self.hidden_dim    = hidden_dim
        self.seq_len       = seq_len
        self.lambda_critic = lambda_critic

        # 嵌入层（与 TAPDT 相同设计）
        self.state_embed   = PhysicsInformedEmbedding(hidden_dim=hidden_dim, dropout=dropout)
        self.task_embedding = nn.Embedding(NUM_TASKS, hidden_dim)
        self.rtg_embed     = nn.Sequential(nn.Linear(1, hidden_dim), nn.LayerNorm(hidden_dim))
        self.action_embed  = nn.Embedding(NUM_ACTIONS + 1, hidden_dim, padding_idx=NUM_ACTIONS)

        # Value Token 嵌入（将 V(s) 标量投影到 hidden_dim）
        self.value_token_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Critic 网络（用于计算 Value Token 内容）
        self.critic = CriticNetwork(hidden_dim=hidden_dim, dropout=dropout)

        # 位置编码：每步 4 个 token，加 1 个 TaskTok
        max_tokens = 1 + seq_len * 4
        self.pos_encoding = PositionalEncoding(hidden_dim, max_len=max_tokens, dropout=dropout)

        # Transformer 主干（每步 4 token，上下文更长）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim), enable_nested_tensor=False,
        )

        # 动作预测头（在 State Token 位置，即每步第 2 个 token）
        self.action_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, NUM_ACTIONS),
        )

    def forward(self, task_ids, states, actions, rtg, mask=None):
        B, L, _ = states.shape
        device   = states.device

        # 嵌入计算
        rtg_normed  = rtg.clamp(-1000, 1000) / 1000.0
        rtg_emb     = self.rtg_embed(rtg_normed)          # (B, L, D)
        state_emb   = self.state_embed(states)             # (B, L, D)
        action_emb  = self.action_embed(actions)           # (B, L, D)

        # Critic 估计 Value Token（停止梯度防止 critic 与 DT 互相干扰）
        with torch.no_grad():
            v_vals = self.critic(states).detach()          # (B, L, 1)
        v_normed   = v_vals.clamp(-1000, 1000) / 1000.0
        value_emb  = self.value_token_embed(v_normed)     # (B, L, D)

        task_tok   = self.task_embedding(task_ids).unsqueeze(1)  # (B, 1, D)

        # 每步 4 token: [RTG, State, Value, Action]
        stacked = torch.stack([rtg_emb, state_emb, value_emb, action_emb], dim=2)  # (B, L, 4, D)
        stacked = stacked.reshape(B, 4 * L, self.hidden_dim)
        tokens  = torch.cat([task_tok, stacked], dim=1)          # (B, 1+4L, D)

        tokens  = self.pos_encoding(tokens)

        total_len   = tokens.size(1)
        causal_mask = torch.triu(torch.ones(total_len, total_len, device=device), diagonal=1).bool()

        out = self.transformer(tokens, mask=causal_mask)  # (B, 1+4L, D)

        # State Token 位置: 1 + t*4 + 1 = 2 + t*4（0-indexed）
        state_positions = torch.arange(L, device=device) * 4 + 2
        state_out       = out[:, state_positions, :]              # (B, L, D)
        action_logits   = self.action_head(state_out)             # (B, L, 5)

        return action_logits

    def compute_loss(self, task_ids, states, actions, rtg, mask):
        """联合损失 = DT 损失 + λ × Critic 监督损失"""
        # DT 损失
        padding   = torch.full((actions.size(0), 1), NUM_ACTIONS, dtype=torch.long, device=actions.device)
        act_input = torch.cat([padding, actions[:, :-1]], dim=1)
        logits    = self.forward(task_ids, states, act_input, rtg, mask)

        valid_logits  = logits[mask]
        valid_targets = actions[mask]
        # 【Route 2】类别加权：逆频率 + clamp，消除 SAT_GEO 策略退化
        counts = torch.bincount(valid_targets, minlength=NUM_ACTIONS).float()
        class_w = (counts.sum() / (NUM_ACTIONS * counts.clamp(min=1.0))).clamp(max=10.0)
        dt_loss  = F.cross_entropy(valid_logits, valid_targets, weight=class_w.to(actions.device))
        accuracy = (valid_logits.argmax(-1) == valid_targets).float().mean()

        # Critic 损失（V(s) → RTG 目标）
        v_pred  = self.critic(states)            # (B, L, 1)
        v_loss  = F.mse_loss(v_pred[mask], rtg[mask].detach())

        total_loss = dt_loss + self.lambda_critic * v_loss
        metrics = {
            'cgdt_cond/total_loss':  total_loss.item(),
            'cgdt_cond/dt_loss':     dt_loss.item(),
            'cgdt_cond/critic_loss': v_loss.item(),
            'cgdt_cond/accuracy':    accuracy.item(),
        }
        return total_loss, metrics

    @torch.no_grad()
    def predict_action(self, task_id, states, actions, rtg) -> int:
        self.eval()
        logits = self.forward(task_id, states, actions, rtg)
        return int(logits[0, -1, :].argmax().item())


# ============================================================
# 工厂函数
# ============================================================

def build_cgdt(mode: str = 'loss_fusion', **kwargs) -> nn.Module:
    """
    根据模式构建 CGDT 模型。

    参数:
      mode : 'loss_fusion' | 'conditioning'
      **kwargs : 传递给对应模型构造函数的超参数

    返回:
      CGDT_LossFusion 或 CGDT_Conditioning 实例
    """
    if mode == 'loss_fusion':
        return CGDT_LossFusion(**kwargs)
    elif mode == 'conditioning':
        return CGDT_Conditioning(**kwargs)
    else:
        raise ValueError(f"未知 CGDT 模式: {mode}，可选: loss_fusion / conditioning")


# ============================================================
# 单元测试
# ============================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    B, L = 4, 20

    for mode in ['loss_fusion', 'conditioning']:
        print(f"\n=== CGDT 模式: {mode} ===")
        model = build_cgdt(mode=mode, hidden_dim=128, num_layers=3, num_heads=4,
                           ffn_dim=256, seq_len=L, dropout=0.1)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"参数量: {n_params:,}")

        task_ids = torch.randint(0, NUM_TASKS, (B,))
        states   = torch.randn(B, L, STATE_DIM)
        actions  = torch.randint(0, NUM_ACTIONS, (B, L))
        rtg      = torch.rand(B, L, 1) * 10
        mask     = torch.ones(B, L, dtype=torch.bool)

        loss, metrics = model.compute_loss(task_ids, states, actions, rtg, mask)
        print(f"Loss: {loss.item():.4f}")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
