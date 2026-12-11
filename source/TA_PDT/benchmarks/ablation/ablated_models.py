"""
ablated_models.py — TA-PDT 消融实验变体
========================================
为证明三个创新点各自的有效性，构建以下消融变体：

1. Vanilla DT          : 去掉全部三个创新点
2. w/o Physics Embed   : PhysicsInformedEmbedding → nn.Linear
3. w/o Task Prompt     : 移除 Task Token（序列仅 [RTG, State, Action]）
4. w/o Traj Filter     : 使用全部训练数据（top_pct=1.0）
5. TA-PDT Full         : 完整模型（作为对照）

每个变体共享 TA-PDT 的 Transformer 骨干，仅在嵌入层和输入结构上不同。

用法:
    from benchmarks.ablation.ablated_models import build_ablation_model
    model = build_ablation_model('wo_physics_embed')
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
import sys
import os

# 添加项目根路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from model_pdt import TAPDT, NUM_ACTIONS, NUM_TASKS, PositionalEncoding
from embed import PhysicsInformedEmbedding


# ================================================================
# 变体 1：Vanilla DT（无物理嵌入 + 无 Task Prompt）
# ================================================================

class VanillaDT(nn.Module):
    """
    标准 Decision Transformer，无任何 TA-PDT 创新点。

    区别:
      - 状态嵌入: nn.Linear(9, hidden_dim)（非物理分离）
      - 无 Task Token（序列仅 [RTG, State, Action]）
      - 无轨迹过滤（通过训练配置控制）
    """

    def __init__(self, hidden_dim=256, num_layers=6, num_heads=8,
                 ffn_dim=1024, seq_len=20, dropout=0.1, max_rtg=50.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.max_rtg = max_rtg

        # 简单线性状态嵌入
        self.state_embed = nn.Sequential(
            nn.Linear(9, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # RTG 嵌入
        self.rtg_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # 动作嵌入
        self.action_embed = nn.Embedding(NUM_ACTIONS + 1, hidden_dim, padding_idx=NUM_ACTIONS)

        # 位置编码：仅 seq_len × 3 个 token（无 Task Token）
        max_tokens = seq_len * 3
        self.pos_encoding = PositionalEncoding(hidden_dim, max_len=max_tokens, dropout=dropout)

        # Transformer 骨干
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim), enable_nested_tensor=False,
        )

        # 动作预测头
        self.action_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, NUM_ACTIONS),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, task_ids, states, actions, rtg, mask=None):
        B, L, _ = states.shape
        device = states.device

        # 计算嵌入
        rtg_normed = rtg.clamp(-self.max_rtg, self.max_rtg) / self.max_rtg
        rtg_emb = self.rtg_embed(rtg_normed)
        state_emb = self.state_embed(states)
        action_emb = self.action_embed(actions)

        # 拼接: [RTG, State, Action] 无 Task Token
        stacked = torch.stack([rtg_emb, state_emb, action_emb], dim=2)
        stacked = stacked.reshape(B, 3 * L, self.hidden_dim)
        tokens = self.pos_encoding(stacked)

        # 因果掩码
        total_len = tokens.size(1)
        causal_mask = torch.triu(torch.ones(total_len, total_len, device=device), diagonal=1).bool()

        # padding mask
        if mask is not None:
            step_mask = ~mask.unsqueeze(2).expand(B, L, 3).reshape(B, 3 * L)
            key_padding_mask = step_mask
        else:
            key_padding_mask = None

        out = self.transformer(tokens, mask=causal_mask, src_key_padding_mask=key_padding_mask)

        # State token 位置（每步第 1 个，0-indexed: 1, 4, 7, ...）
        state_positions = torch.arange(L, device=device) * 3 + 1
        state_out = out[:, state_positions, :]
        action_logits = self.action_head(state_out)

        return action_logits

    def compute_loss(self, task_ids, states, actions, rtg, mask):
        padding = torch.full((actions.size(0), 1), NUM_ACTIONS,
                             dtype=torch.long, device=actions.device)
        actions_input = torch.cat([padding, actions[:, :-1]], dim=1)

        logits = self.forward(task_ids, states, actions_input, rtg, mask)

        valid_logits = logits[mask]
        valid_targets = actions[mask]

        counts = torch.bincount(valid_targets, minlength=NUM_ACTIONS).float()
        class_w = (counts.sum() / (NUM_ACTIONS * counts.clamp(min=1.0))).clamp(max=10.0)
        loss = nn.functional.cross_entropy(valid_logits, valid_targets, weight=class_w.to(actions.device))

        with torch.no_grad():
            accuracy = (valid_logits.argmax(-1) == valid_targets).float().mean()

        return loss, accuracy


# ================================================================
# 变体 2：w/o Physics Embedding
# ================================================================

class TAPDT_NoPhysicsEmbed(TAPDT):
    """
    TA-PDT 去掉物理感知嵌入 → 替换为简单 nn.Linear。

    继承 TAPDT，仅替换 state_embed 层。
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 覆盖 state_embed
        self.state_embed = nn.Sequential(
            nn.Linear(9, kwargs.get('hidden_dim', 256)),
            nn.LayerNorm(kwargs.get('hidden_dim', 256)),
        )
        # 重新初始化
        self._init_weights()


# ================================================================
# 变体 3：w/o Task Prompt
# ================================================================

class TAPDT_NoTaskPrompt(nn.Module):
    """
    TA-PDT 去掉 Task Token → 序列结构与 Vanilla DT 相同，
    但保留 PhysicsInformedEmbedding。

    序列: [RTG_1, State_1, Act_1, RTG_2, State_2, Act_2, ...]
    """

    def __init__(self, hidden_dim=256, num_layers=6, num_heads=8,
                 ffn_dim=1024, seq_len=20, dropout=0.1, max_rtg=50.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.max_rtg = max_rtg

        # 保留物理嵌入
        self.state_embed = PhysicsInformedEmbedding(hidden_dim=hidden_dim, dropout=dropout)

        # RTG / Action 嵌入
        self.rtg_embed = nn.Sequential(nn.Linear(1, hidden_dim), nn.LayerNorm(hidden_dim))
        self.action_embed = nn.Embedding(NUM_ACTIONS + 1, hidden_dim, padding_idx=NUM_ACTIONS)

        max_tokens = seq_len * 3  # 无 Task Token
        self.pos_encoding = PositionalEncoding(hidden_dim, max_len=max_tokens, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim), enable_nested_tensor=False,
        )

        self.action_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, NUM_ACTIONS),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, task_ids, states, actions, rtg, mask=None):
        B, L, _ = states.shape
        device = states.device

        rtg_normed = rtg.clamp(-self.max_rtg, self.max_rtg) / self.max_rtg
        rtg_emb = self.rtg_embed(rtg_normed)
        state_emb = self.state_embed(states)
        action_emb = self.action_embed(actions)

        stacked = torch.stack([rtg_emb, state_emb, action_emb], dim=2)
        stacked = stacked.reshape(B, 3 * L, self.hidden_dim)
        tokens = self.pos_encoding(stacked)

        total_len = tokens.size(1)
        causal_mask = torch.triu(torch.ones(total_len, total_len, device=device), diagonal=1).bool()

        if mask is not None:
            step_mask = ~mask.unsqueeze(2).expand(B, L, 3).reshape(B, 3 * L)
            key_padding_mask = step_mask
        else:
            key_padding_mask = None

        out = self.transformer(tokens, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        state_positions = torch.arange(L, device=device) * 3 + 1
        state_out = out[:, state_positions, :]
        action_logits = self.action_head(state_out)

        return action_logits

    def compute_loss(self, task_ids, states, actions, rtg, mask):
        padding = torch.full((actions.size(0), 1), NUM_ACTIONS,
                             dtype=torch.long, device=actions.device)
        actions_input = torch.cat([padding, actions[:, :-1]], dim=1)

        logits = self.forward(task_ids, states, actions_input, rtg, mask)

        valid_logits = logits[mask]
        valid_targets = actions[mask]

        counts = torch.bincount(valid_targets, minlength=NUM_ACTIONS).float()
        class_w = (counts.sum() / (NUM_ACTIONS * counts.clamp(min=1.0))).clamp(max=10.0)
        loss = nn.functional.cross_entropy(valid_logits, valid_targets, weight=class_w.to(actions.device))

        with torch.no_grad():
            accuracy = (valid_logits.argmax(-1) == valid_targets).float().mean()

        return loss, accuracy


# ================================================================
# 工厂函数
# ================================================================

def build_ablation_model(variant: str, **kwargs) -> nn.Module:
    """
    构建消融实验模型。

    参数:
        variant: 'full' | 'vanilla_dt' | 'wo_physics_embed' | 'wo_task_prompt' | 'wo_traj_filter'
        **kwargs: 超参（hidden_dim, num_layers, ...）

    注意: 'wo_traj_filter' 使用完整 TA-PDT 模型，仅在构建数据集时设 top_pct=1.0
    """
    default_kwargs = {
        'hidden_dim': 256, 'num_layers': 6, 'num_heads': 8,
        'ffn_dim': 1024, 'seq_len': 20, 'dropout': 0.1, 'max_rtg': 50.0,
    }
    default_kwargs.update(kwargs)

    if variant == 'full' or variant == 'wo_traj_filter':
        model = TAPDT(**default_kwargs)
    elif variant == 'vanilla_dt':
        model = VanillaDT(**default_kwargs)
    elif variant == 'wo_physics_embed':
        model = TAPDT_NoPhysicsEmbed(**default_kwargs)
    elif variant == 'wo_task_prompt':
        model = TAPDT_NoTaskPrompt(**default_kwargs)
    else:
        raise ValueError(f"未知消融变体: {variant}。可选: "
                         f"full / vanilla_dt / wo_physics_embed / wo_task_prompt / wo_traj_filter")

    return model


# ================================================================
# 单元测试
# ================================================================
if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    torch.manual_seed(42)
    B, L = 4, 20

    for variant in ['full', 'vanilla_dt', 'wo_physics_embed', 'wo_task_prompt']:
        print(f"\n{'='*60}")
        print(f"  变体: {variant}")
        print(f"{'='*60}")

        model = build_ablation_model(variant, hidden_dim=128, num_layers=3, num_heads=4,
                                     ffn_dim=256, seq_len=L)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  参数量: {n_params:,}")

        # 测试前向
        task_ids = torch.randint(0, NUM_TASKS, (B,))
        states = torch.randn(B, L, 9)
        actions = torch.randint(0, NUM_ACTIONS, (B, L))
        rtg = torch.rand(B, L, 1) * 10
        mask = torch.ones(B, L, dtype=torch.bool)

        loss, acc = model.compute_loss(task_ids, states, actions, rtg, mask)
        print(f"  Loss: {loss.item():.4f}, Acc: {acc.item():.4f}")
