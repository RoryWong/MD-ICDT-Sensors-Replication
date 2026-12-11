"""
embed.py
========
海上多模通信 TA-PDT 项目 —— 物理感知异构特征嵌入模块

【创新点2：Physics-Informed Heterogeneous Feature Embedding】
核心思想：
  传统 DT 使用单一 nn.Linear 将全部状态特征拍扁（会造成"特征湮灭"）。
  本模块将 9 维状态向量解耦为三个物理上相互独立的子空间，分别用独立
  的 MLP 进行编码，再拼接融合，向大模型注入通信物理先验知识。

三路子空间：
  ① env_embed      [4 维]: distance_to_shore_m, distance_to_bs_m, sea_douglas, speed_kn
                            → 描述"船舶所处的宏观物理环境"
  ② fast_net_embed [2 维]: LTE_snr_db, SAT_LEO_snr_db
                            → 描述"低延迟/高带宽网络质量"（快网络组）
  ③ wide_net_embed [3 维]: SAT_GEO_snr_db, LoRa_snr_db, VHF_snr_db
                            → 描述"广覆盖/高延迟网络质量"（广覆盖组）

融合公式：
  E_state(s_t) = LayerNorm( Linear( [env_embed ⊕ fast_net_embed ⊕ wide_net_embed] ) )

参考设计：
  - Multi-Modal Offline Reinforcement Learning（分离 Embedding 范式）
  - MDPI 海事链路选择：分段统计 + 特征工程（Hoeft et al., Sensors 2023）
"""

import torch
import torch.nn as nn
from typing import Tuple


# 与 dataset.py 中 ALL_STATE_FEATURES 顺序一致
ENV_DIM      = 4   # [dist_shore, dist_bs, sea_douglas, speed_kn]
FAST_NET_DIM = 2   # [LTE_snr, SAT_LEO_snr]
WIDE_NET_DIM = 3   # [SAT_GEO_snr, LoRa_snr, VHF_snr]
STATE_DIM    = ENV_DIM + FAST_NET_DIM + WIDE_NET_DIM  # = 9


def _build_mlp(in_dim: int, hidden_dim: int, out_dim: int,
               num_hidden_layers: int = 1,
               activation=nn.ReLU,
               dropout: float = 0.0) -> nn.Sequential:
    """
    辅助函数：快速构建 MLP
    结构: Linear(in→hidden) → [Act → Dropout → Linear(hidden→hidden)] × n → Linear(→out)
    """
    layers = [nn.Linear(in_dim, hidden_dim), activation()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    for _ in range(num_hidden_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), activation()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class PhysicsInformedEmbedding(nn.Module):
    """
    【创新点2】物理感知异构特征嵌入层

    输入:
      states : (batch, seq_len, STATE_DIM=9)  已归一化的状态张量

    输出:
      embedded : (batch, seq_len, hidden_dim)  嵌入后的状态表示

    参数:
      hidden_dim      : 最终输出维度（与 Transformer hidden_dim 一致，默认 256）
      env_out_dim     : 环境子空间编码维度（默认 128）
      fast_out_dim    : 快网络子空间编码维度（默认 64）
      wide_out_dim    : 广覆盖子空间编码维度（默认 64）
      mlp_hidden_dim  : 各子 MLP 中间隐层维度（默认 64）
      dropout         : Dropout 比率（默认 0.1）
    """

    def __init__(self,
                 hidden_dim:     int = 256,
                 env_out_dim:    int = 128,
                 fast_out_dim:   int = 64,
                 wide_out_dim:   int = 64,
                 mlp_hidden_dim: int = 64,
                 dropout:        float = 0.1):
        super().__init__()

        # ① 环境特征子空间 MLP（处理距离、海况、船速）
        # 物理含义：船舶的宏观运动状态，变化相对缓慢，数值量纲差异大
        self.env_embed = _build_mlp(
            in_dim=ENV_DIM,
            hidden_dim=mlp_hidden_dim,
            out_dim=env_out_dim,
            num_hidden_layers=1,
            dropout=dropout,
        )

        # ② 快网络特征子空间 MLP（LTE + LEO）
        # 物理含义：低延迟高带宽网络，信道质量随船速/距离快速变化
        self.fast_net_embed = _build_mlp(
            in_dim=FAST_NET_DIM,
            hidden_dim=mlp_hidden_dim,
            out_dim=fast_out_dim,
            num_hidden_layers=1,
            dropout=dropout,
        )

        # ③ 广覆盖网络特征子空间 MLP（GEO + LoRa + VHF）
        # 物理含义：高延迟/低速率但覆盖极广，信道质量相对稳定
        self.wide_net_embed = _build_mlp(
            in_dim=WIDE_NET_DIM,
            hidden_dim=mlp_hidden_dim,
            out_dim=wide_out_dim,
            num_hidden_layers=1,
            dropout=dropout,
        )

        # 融合层：将三路拼接后投影到 hidden_dim
        concat_dim = env_out_dim + fast_out_dim + wide_out_dim  # 128+64+64=256
        self.fusion = nn.Sequential(
            nn.Linear(concat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # 保存配置，供外部查询
        self.hidden_dim   = hidden_dim
        self.env_out_dim  = env_out_dim
        self.fast_out_dim = fast_out_dim
        self.wide_out_dim = wide_out_dim

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        参数:
          states : (batch, seq_len, 9)  或  (batch, 9)

        返回:
          embedded : (batch, seq_len, hidden_dim)  或  (batch, hidden_dim)
        """
        # 兼容 2D / 3D 输入
        squeeze = (states.dim() == 2)
        if squeeze:
            states = states.unsqueeze(1)  # → (B, 1, 9)

        # ——— 按物理子空间切片 ———
        # 切片顺序与 dataset.py 中 ALL_STATE_FEATURES 对齐:
        #   [0:4]  → ENV_FEATURES
        #   [4:6]  → FAST_NET_FEATURES
        #   [6:9]  → WIDE_NET_FEATURES
        s_env      = states[..., :ENV_DIM]                          # (..., 4)
        s_fast     = states[..., ENV_DIM: ENV_DIM + FAST_NET_DIM]  # (..., 2)
        s_wide     = states[..., ENV_DIM + FAST_NET_DIM:]           # (..., 3)

        # ——— 各子空间独立编码 ———
        e_env  = self.env_embed(s_env)      # (..., 128)
        e_fast = self.fast_net_embed(s_fast) # (..., 64)
        e_wide = self.wide_net_embed(s_wide) # (..., 64)

        # ——— 拼接融合（⊕ 符号） ———
        concat   = torch.cat([e_env, e_fast, e_wide], dim=-1)  # (..., 256)
        embedded = self.fusion(concat)                          # (..., hidden_dim)

        if squeeze:
            embedded = embedded.squeeze(1)  # → (B, hidden_dim)

        return embedded

    def get_subspace_embeddings(self, states: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        调试/可视化接口：分别返回三路子空间的编码向量。
        返回 (e_env, e_fast, e_wide)，维度同上。
        """
        if states.dim() == 2:
            states = states.unsqueeze(1)
        s_env  = states[..., :ENV_DIM]
        s_fast = states[..., ENV_DIM: ENV_DIM + FAST_NET_DIM]
        s_wide = states[..., ENV_DIM + FAST_NET_DIM:]
        return (
            self.env_embed(s_env).squeeze(1),
            self.fast_net_embed(s_fast).squeeze(1),
            self.wide_net_embed(s_wide).squeeze(1),
        )


# ============================================================
# 单元测试
# ============================================================
if __name__ == '__main__':
    batch, seq = 4, 20
    states = torch.randn(batch, seq, STATE_DIM)

    model = PhysicsInformedEmbedding(hidden_dim=256)
    out   = model(states)
    print(f"输入形状:  {states.shape}")
    print(f"输出形状:  {out.shape}")  # 期望: (4, 20, 256)
    print(f"参数量:    {sum(p.numel() for p in model.parameters()):,}")

    # 测试 2D 输入
    out2d = model(torch.randn(4, STATE_DIM))
    print(f"2D输出形状: {out2d.shape}")  # 期望: (4, 256)
