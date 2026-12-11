"""
dqn.py — DQN (Deep Q-Network) 在线 RL 基线
===========================================
用于海上多模通信网络选择的 DQN 基线。

特性:
  - Double DQN (防高估)
  - Prioritized Experience Replay (可选)
  - Epsilon-greedy 探索
  - Target Network 软更新
  - 多业务感知（service_type 作为额外输入维度）

参考:
  Mnih et al., "Human-level control through deep RL", Nature 2015
  Van Hasselt et al., "Deep RL with Double Q-Learning", AAAI 2016

用法:
    from benchmarks.baselines.online_rl.dqn import DQNAgent, train_dqn
    agent = DQNAgent(state_dim=9, num_actions=5)
    train_dqn(agent, env, num_episodes=500)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque, namedtuple
from typing import Dict, List, Tuple, Optional
import random

# 网络名称
NETWORK_NAMES = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']

# 经验回放样本
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done', 'service_type'])

# 业务类型 → one-hot 索引
SERVICE_TYPES = ['video_streaming', 'voice_call', 'sensor_data', 'file_transfer', 'safety_message']
SERVICE_TO_IDX = {s: i for i, s in enumerate(SERVICE_TYPES)}
NUM_SERVICES = len(SERVICE_TYPES)


def _build_mlp(in_dim, hidden_dims, out_dim, dropout=0.0):
    """构建 MLP。"""
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class DQNNetwork(nn.Module):
    """
    DQN 网络：状态 → Q 值。

    支持可选的 service_type one-hot 拼接，
    使单一网络能感知不同业务类型的偏好。
    """

    def __init__(
        self,
        state_dim: int = 9,
        num_actions: int = 5,
        hidden_dims: Tuple[int, ...] = (256, 256),
        use_service_type: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.use_service_type = use_service_type
        input_dim = state_dim + (NUM_SERVICES if use_service_type else 0)

        self.net = _build_mlp(input_dim, list(hidden_dims), num_actions, dropout=dropout)

    def forward(self, state: torch.Tensor, service_type: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        state: (B, 9) 或 (9,)
        service_type: (B,) 或 scalar — service_type 索引 0-4
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)

        if self.use_service_type and service_type is not None:
            if isinstance(service_type, (int, np.integer)):
                svc_onehot = torch.zeros(1, NUM_SERVICES, device=state.device)
                svc_onehot[0, int(service_type)] = 1.0
            elif service_type.dim() == 0:
                svc_onehot = torch.zeros(1, NUM_SERVICES, device=state.device)
                svc_onehot[0, service_type.item()] = 1.0
            else:
                svc_onehot = F.one_hot(service_type.long(), num_classes=NUM_SERVICES).float()

            if svc_onehot.size(0) == 1 and state.size(0) > 1:
                svc_onehot = svc_onehot.expand(state.size(0), -1)

            x = torch.cat([state, svc_onehot], dim=-1)
        else:
            x = state

        return self.net(x)


class DQNAgent:
    """
    Double DQN 智能体。

    参数:
        state_dim       : 状态维度 (9)
        num_actions     : 动作数 (5)
        hidden_dims     : 隐层维度
        lr              : 学习率
        gamma           : 折扣因子
        epsilon_start   : 初始探索率
        epsilon_end     : 最终探索率
        epsilon_decay   : 探索率衰减（每步）
        target_update_freq : 目标网络更新频率（步）
        tau             : 软更新系数
        buffer_size     : 经验回放缓冲区大小
        batch_size      : 训练批量
        use_double_dqn  : 是否使用 Double DQN
        use_service_type: 是否将 service_type 作为输入
        device          : 运行设备
    """

    def __init__(
        self,
        state_dim: int = 9,
        num_actions: int = 5,
        hidden_dims: Tuple[int, ...] = (256, 256),
        lr: float = 3e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9995,
        target_update_freq: int = 100,
        tau: float = 0.005,
        buffer_size: int = 100000,
        batch_size: int = 64,
        use_double_dqn: bool = True,
        use_service_type: bool = True,
        device: str = 'auto',
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.tau = tau
        self.batch_size = batch_size
        self.use_double_dqn = use_double_dqn
        self.use_service_type = use_service_type

        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Q 网络 + 目标网络
        self.q_net = DQNNetwork(
            state_dim, num_actions, hidden_dims,
            use_service_type=use_service_type,
        ).to(self.device)
        self.q_target = DQNNetwork(
            state_dim, num_actions, hidden_dims,
            use_service_type=use_service_type,
        ).to(self.device)
        self.q_target.load_state_dict(self.q_net.state_dict())
        for p in self.q_target.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay_buffer = deque(maxlen=buffer_size)
        self.train_step_count = 0

    def select_action(self, state: np.ndarray, service_type: str = 'video_streaming',
                      evaluate: bool = False) -> int:
        """
        选择动作（epsilon-greedy）。

        参数:
            state: (9,) 状态向量
            service_type: 业务类型字符串
            evaluate: True=纯贪心（评估模式）
        """
        if not evaluate and random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)

        state_t = torch.from_numpy(state).float().to(self.device)
        svc_idx = SERVICE_TO_IDX.get(service_type, 0)

        with torch.no_grad():
            q_vals = self.q_net(state_t, service_type=svc_idx)
            return int(q_vals.argmax().item())

    def store_experience(
        self, state: np.ndarray, action: int, reward: float,
        next_state: np.ndarray, done: bool, service_type: str,
    ):
        """存储经验到回放缓冲区。"""
        self.replay_buffer.append(Experience(state, action, reward, next_state, done, service_type))

    def train_step(self) -> Dict[str, float]:
        """执行一步训练。"""
        if len(self.replay_buffer) < self.batch_size:
            return {'dqn/loss': 0.0, 'dqn/q_mean': 0.0}

        # 采样
        batch = random.sample(self.replay_buffer, self.batch_size)
        states = torch.from_numpy(np.stack([e.state for e in batch])).float().to(self.device)
        actions = torch.tensor([e.action for e in batch], dtype=torch.long).to(self.device)
        rewards = torch.tensor([e.reward for e in batch], dtype=torch.float32).to(self.device)
        next_states = torch.from_numpy(np.stack([e.next_state for e in batch])).float().to(self.device)
        dones = torch.tensor([e.done for e in batch], dtype=torch.float32).to(self.device)
        svc_indices = torch.tensor(
            [SERVICE_TO_IDX.get(e.service_type, 0) for e in batch], dtype=torch.long
        ).to(self.device)

        # 当前 Q 值
        q_vals = self.q_net(states, service_type=svc_indices)
        q_chosen = q_vals.gather(1, actions.unsqueeze(1)).squeeze(1)

        # 目标 Q 值
        with torch.no_grad():
            if self.use_double_dqn:
                next_q = self.q_net(next_states, service_type=svc_indices)
                next_actions = next_q.argmax(dim=1)
                next_q_target = self.q_target(next_states, service_type=svc_indices)
                q_next = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            else:
                next_q_target = self.q_target(next_states, service_type=svc_indices)
                q_next = next_q_target.max(dim=1).values

            q_target = rewards + self.gamma * q_next * (1 - dones)

        # 损失
        loss = F.smooth_l1_loss(q_chosen, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # 衰减探索率
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # 更新目标网络
        self.train_step_count += 1
        if self.train_step_count % self.target_update_freq == 0:
            self._soft_update_target()

        return {
            'dqn/loss': loss.item(),
            'dqn/q_mean': q_chosen.mean().item(),
            'dqn/epsilon': self.epsilon,
        }

    def _soft_update_target(self):
        """Polyak 软更新。"""
        for p_online, p_target in zip(self.q_net.parameters(), self.q_target.parameters()):
            p_target.data.copy_(self.tau * p_online.data + (1 - self.tau) * p_target.data)

    def save(self, path: str):
        torch.save({
            'q_net': self.q_net.state_dict(),
            'q_target': self.q_target.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'train_step': self.train_step_count,
        }, path)
        print(f"[DQN] 模型已保存: {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt['q_net'])
        self.q_target.load_state_dict(ckpt['q_target'])
        self.optimizer.load_state_dict(ckpt.get('optimizer', self.optimizer.state_dict()))
        self.train_step_count = ckpt.get('train_step', 0)
        print(f"[DQN] 模型已加载: {path} (step={self.train_step_count})")


def train_dqn(
    agent: DQNAgent,
    env,  # MaritimeNetworkEnv
    num_episodes: int = 500,
    eval_episodes: int = 5,
    eval_interval: int = 50,
    verbose: bool = True,
) -> Dict[str, list]:
    """
    训练 DQN 智能体。

    参数:
        agent: DQNAgent 实例
        env: MaritimeNetworkEnv 实例
        num_episodes: 训练 episode 数
        eval_episodes: 评估时使用的 episode 数
        eval_interval: 评估间隔
        verbose: 是否打印训练日志

    返回:
        训练历史记录
    """
    history = {
        'episode_rewards': [],
        'eval_rewards': [],
        'eval_accuracies': [],
        'losses': [],
    }

    total_steps = 0

    for ep in range(1, num_episodes + 1):
        obs, info = env.reset()
        svc = info['service_type']
        ep_reward = 0.0
        ep_losses = []

        while True:
            action = agent.select_action(obs, svc)
            next_obs, reward, terminated, truncated, info = env.step(action)

            agent.store_experience(obs, action, reward, next_obs, terminated or truncated, svc)
            metrics = agent.train_step()

            if metrics['dqn/loss'] > 0:
                ep_losses.append(metrics['dqn/loss'])

            ep_reward += reward
            total_steps += 1
            obs = next_obs

            if terminated or truncated:
                break

        history['episode_rewards'].append(ep_reward)
        if ep_losses:
            history['losses'].append(np.mean(ep_losses))

        if verbose and ep % 10 == 0:
            print(f"[DQN] Ep {ep:4d}/{num_episodes} | "
                  f"Reward: {ep_reward:.3f} | "
                  f"Epsilon: {agent.epsilon:.3f} | "
                  f"Steps: {total_steps} | "
                  f"Buffer: {len(agent.replay_buffer)}")

        # 定期评估
        if ep % eval_interval == 0 and hasattr(env, 'total_episodes'):
            eval_reward, eval_acc = _eval_dqn(agent, env, num_eps=eval_episodes)
            history['eval_rewards'].append(eval_reward)
            history['eval_accuracies'].append(eval_acc)
            if verbose:
                print(f"  [Eval] Reward: {eval_reward:.3f} | Acc: {eval_acc:.4f}")

    return history


def _eval_dqn(agent: DQNAgent, env, num_eps: int = 5) -> Tuple[float, float]:
    """评估 DQN 策略。"""
    total_reward = 0.0
    correct = 0
    total = 0
    n_eps = 0

    for _ in range(num_eps):
        obs, info = env.reset()
        svc = info['service_type']
        ep_reward = 0.0

        while True:
            action = agent.select_action(obs, svc, evaluate=True)
            next_obs, reward, terminated, truncated, info = env.step(action)

            gt_action = info.get('gt_action', -1)
            if gt_action >= 0:
                correct += (action == gt_action)
                total += 1

            ep_reward += reward
            obs = next_obs

            if terminated or truncated:
                break

        total_reward += ep_reward
        n_eps += 1

    avg_reward = total_reward / max(n_eps, 1)
    accuracy = correct / max(total, 1)
    return avg_reward, accuracy


# ================================================================
# 单元测试
# ================================================================
if __name__ == '__main__':
    import sys
    from env import MaritimeNetworkEnv

    csv_path = sys.argv[1] if len(sys.argv) > 1 else '../../../training_data.csv'

    env = MaritimeNetworkEnv(csv_path)
    agent = DQNAgent(
        state_dim=9, num_actions=5, hidden_dims=(128, 128),
        lr=1e-3, gamma=0.99, epsilon_decay=0.995,
    )

    print(f"Q-Network 参数量: {sum(p.numel() for p in agent.q_net.parameters()):,}")
    print(f"训练前随机探索 (3 episodes)…")

    for ep in range(3):
        obs, info = env.reset()
        svc = info['service_type']
        ep_reward = 0.0
        steps = 0
        while True:
            action = agent.select_action(obs, svc)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.store_experience(obs, action, reward, next_obs, terminated, svc)
            ep_reward += reward
            steps += 1
            obs = next_obs
            if terminated:
                break
        print(f"  Ep {ep+1}: steps={steps}, reward={ep_reward:.3f}, "
              f"buffer={len(agent.replay_buffer)}")

    # 几步训练
    print(f"\n训练 100 步…")
    for _ in range(100):
        metrics = agent.train_step()
        if metrics['dqn/loss'] > 0 and _ % 20 == 0:
            print(f"  Step {_}: loss={metrics['dqn/loss']:.4f}, "
                  f"q_mean={metrics['dqn/q_mean']:.3f}, eps={metrics['dqn/epsilon']:.3f}")
