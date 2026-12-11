"""
ppo.py — PPO (Proximal Policy Optimization) 在线 RL 基线
==========================================================
用于海上多模通信网络选择的 PPO 基线。

特性:
  - Actor-Critic 架构
  - PPO-Clip 目标函数
  - GAE (Generalized Advantage Estimation)
  - 多业务感知（service_type 作为条件输入）

参考:
  Schulman et al., "Proximal Policy Optimization Algorithms", arXiv 2017

用法:
    from benchmarks.baselines.online_rl.ppo import PPOAgent, train_ppo
    agent = PPOAgent(state_dim=9, num_actions=5)
    train_ppo(agent, env, num_episodes=500)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from collections import deque

NETWORK_NAMES = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']

SERVICE_TYPES = ['video_streaming', 'voice_call', 'sensor_data', 'file_transfer', 'safety_message']
SERVICE_TO_IDX = {s: i for i, s in enumerate(SERVICE_TYPES)}
NUM_SERVICES = len(SERVICE_TYPES)


def _build_mlp(in_dim, hidden_dims, out_dim, dropout=0.0):
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class PPONetwork(nn.Module):
    """Actor-Critic 网络：共享躯干 + 独立头。"""

    def __init__(
        self,
        state_dim: int = 9,
        num_actions: int = 5,
        hidden_dims: Tuple[int, ...] = (256, 256),
        use_service_type: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.use_service_type = use_service_type
        input_dim = state_dim + (NUM_SERVICES if use_service_type else 0)

        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Actor 头（策略）
        self.actor = _build_mlp(hidden_dims[0], list(hidden_dims[1:]), num_actions, dropout)
        # Critic 头（价值）
        self.critic = _build_mlp(hidden_dims[0], list(hidden_dims[1:]), 1, dropout)

    def forward(self, state: torch.Tensor, service_type: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (action_logits, value)。"""
        if state.dim() == 1:
            state = state.unsqueeze(0)

        if self.use_service_type and service_type is not None:
            if isinstance(service_type, (int, np.integer)):
                svc_onehot = torch.zeros(state.size(0), NUM_SERVICES, device=state.device)
                svc_onehot[:, int(service_type)] = 1.0
            elif service_type.dim() == 0:
                svc_onehot = torch.zeros(state.size(0), NUM_SERVICES, device=state.device)
                svc_onehot[:, service_type.item()] = 1.0
            else:
                svc_onehot = F.one_hot(service_type.long(), num_classes=NUM_SERVICES).float()

            x = torch.cat([state, svc_onehot], dim=-1)
        else:
            x = state

        shared_out = self.shared(x)
        logits = self.actor(shared_out)
        value = self.critic(shared_out)
        return logits, value

    def get_action(self, state: np.ndarray, service_type: str = 'video_streaming',
                   evaluate: bool = False) -> Tuple[int, float, float]:
        """
        采样动作。

        返回:
            action, log_prob, value
        """
        state_t = torch.from_numpy(state).float().unsqueeze(0)
        svc_idx = SERVICE_TO_IDX.get(service_type, 0)
        svc_t = torch.tensor([svc_idx], dtype=torch.long)

        # 获取模型所在设备
        device = next(self.parameters()).device
        state_t = state_t.to(device)
        svc_t = svc_t.to(device)

        with torch.no_grad():
            logits, value = self.forward(state_t, svc_t)
            probs = F.softmax(logits, dim=-1)

            if evaluate:
                action = int(probs.argmax().item())
                log_prob = torch.log(probs[0, action] + 1e-10).item()
            else:
                dist = torch.distributions.Categorical(probs)
                action = int(dist.sample().item())
                log_prob = float(dist.log_prob(torch.tensor(action, device=device)))

        return action, log_prob, float(value.item())


class PPOAgent:
    """
    PPO (Proximal Policy Optimization) 智能体。

    参数:
        state_dim       : 状态维度 (9)
        num_actions     : 动作数 (5)
        hidden_dims     : 隐层维度
        lr              : 学习率
        gamma           : 折扣因子
        gae_lambda      : GAE lambda
        clip_epsilon    : PPO clip 范围
        c1              : Value loss 系数
        c2              : Entropy bonus 系数
        update_epochs   : 每批数据更新次数
        batch_size      : 更新时的 mini-batch 大小
        horizon         : 每 episode 最大步数后做一次更新
        device          : 运行设备
    """

    def __init__(
        self,
        state_dim: int = 9,
        num_actions: int = 5,
        hidden_dims: Tuple[int, ...] = (256, 256),
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        c1: float = 0.5,
        c2: float = 0.01,
        update_epochs: int = 10,
        batch_size: int = 64,
        horizon: int = 2048,
        use_service_type: bool = True,
        device: str = 'auto',
    ):
        self.num_actions = num_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.c1 = c1
        self.c2 = c2
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self.horizon = horizon
        self.use_service_type = use_service_type

        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.network = PPONetwork(
            state_dim, num_actions, hidden_dims, use_service_type,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)

        # 经验缓存
        self._reset_buffer()

    def _reset_buffer(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.service_types = []

    def select_action(self, state: np.ndarray, service_type: str = 'video_streaming',
                      evaluate: bool = False) -> int:
        """选择动作（不记录到缓存）。"""
        action, _, _ = self.network.get_action(state, service_type, evaluate)
        return action

    def store_transition(self, state: np.ndarray, action: int, reward: float,
                         next_state: np.ndarray, done: bool, service_type: str,
                         log_prob: float, value: float):
        """存储一步经验。"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)
        self.service_types.append(service_type)

        # Horizon 达到后做 PPO 更新
        if len(self.states) >= self.horizon:
            self.update()

    def update(self):
        """PPO 更新（GAE + Clipped Objective）。"""
        if len(self.states) < 2:
            self._reset_buffer()
            return

        # 计算 GAE 和 returns
        advantages = []
        returns = []
        gae = 0.0

        for t in reversed(range(len(self.rewards))):
            if t == len(self.rewards) - 1:
                next_value = 0.0  # 最后一步
            else:
                next_value = self.values[t + 1]

            delta = self.rewards[t] + self.gamma * next_value * (1 - self.dones[t]) - self.values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + self.values[t])

        advantages = torch.tensor(advantages, dtype=torch.float32).to(self.device)
        returns = torch.tensor(returns, dtype=torch.float32).to(self.device)
        old_log_probs = torch.tensor(self.log_probs, dtype=torch.float32).to(self.device)
        actions_t = torch.tensor(self.actions, dtype=torch.long).to(self.device)

        # 归一化 advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n_samples = len(self.states)
        total_loss = 0.0

        for _ in range(self.update_epochs):
            indices = torch.randperm(n_samples)
            for start in range(0, n_samples, self.batch_size):
                batch_idx = indices[start:start + self.batch_size]

                batch_states = torch.from_numpy(
                    np.stack([self.states[i] for i in batch_idx])
                ).float().to(self.device)

                batch_svc = torch.tensor(
                    [SERVICE_TO_IDX.get(self.service_types[i], 0) for i in batch_idx],
                    dtype=torch.long
                ).to(self.device)

                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]
                batch_actions = actions_t[batch_idx]

                # 前向
                logits, values = self.network(batch_states, batch_svc)
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # PPO Clip 损失
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value 损失
                value_loss = F.mse_loss(values.squeeze(-1), batch_returns)

                # 总损失
                loss = policy_loss + self.c1 * value_loss - self.c2 * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
                self.optimizer.step()

                total_loss += loss.item()

        self._reset_buffer()

    def save(self, path: str):
        torch.save({
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
        print(f"[PPO] 模型已保存: {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.network.load_state_dict(ckpt['network'])
        self.optimizer.load_state_dict(ckpt.get('optimizer', self.optimizer.state_dict()))
        print(f"[PPO] 模型已加载: {path}")


def train_ppo(
    agent: PPOAgent,
    env,  # MaritimeNetworkEnv
    num_episodes: int = 500,
    eval_interval: int = 50,
    verbose: bool = True,
) -> Dict[str, list]:
    """
    训练 PPO 智能体。
    """
    history = {
        'episode_rewards': [],
        'eval_rewards': [],
        'eval_accuracies': [],
    }

    total_steps = 0

    for ep in range(1, num_episodes + 1):
        obs, info = env.reset()
        svc = info['service_type']
        ep_reward = 0.0

        while True:
            action, log_prob, value = agent.network.get_action(obs, svc)
            next_obs, reward, terminated, truncated, info = env.step(action)

            agent.store_transition(obs, action, reward, next_obs, terminated or truncated,
                                   svc, log_prob, value)

            ep_reward += reward
            total_steps += 1
            obs = next_obs

            if terminated or truncated:
                break

        history['episode_rewards'].append(ep_reward)

        if verbose and ep % 10 == 0:
            print(f"[PPO] Ep {ep:4d}/{num_episodes} | Reward: {ep_reward:.3f} | Steps: {total_steps}")

        # 定期评估
        if ep % eval_interval == 0:
            eval_reward, eval_acc = _eval_ppo(agent, env, num_eps=5)
            history['eval_rewards'].append(eval_reward)
            history['eval_accuracies'].append(eval_acc)
            if verbose:
                print(f"  [Eval] Reward: {eval_reward:.3f} | Acc: {eval_acc:.4f}")

    # 最后强制更新
    if len(agent.states) > 0:
        agent.update()

    return history


def _eval_ppo(agent: PPOAgent, env, num_eps: int = 5) -> Tuple[float, float]:
    """评估 PPO 策略。"""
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

    return total_reward / max(n_eps, 1), correct / max(total, 1)


# ================================================================
# 单元测试
# ================================================================
if __name__ == '__main__':
    import sys
    from env import MaritimeNetworkEnv

    csv_path = sys.argv[1] if len(sys.argv) > 1 else '../../../training_data.csv'
    env = MaritimeNetworkEnv(csv_path)

    agent = PPOAgent(
        state_dim=9, num_actions=5, hidden_dims=(128, 128),
        lr=1e-3, horizon=256, use_service_type=True,
    )
    print(f"PPO 网络参数量: {sum(p.numel() for p in agent.network.parameters()):,}")

    print("训练前随机探索 (3 episodes)…")
    for ep in range(3):
        obs, info = env.reset()
        svc = info['service_type']
        ep_reward = 0.0
        while True:
            action, log_prob, value = agent.network.get_action(obs, svc)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, terminated, svc, log_prob, value)
            ep_reward += reward
            obs = next_obs
            if terminated:
                break
        print(f"  Ep {ep+1}: reward={ep_reward:.3f}, buffer={len(agent.states)}")

    if len(agent.states) > 0:
        print(f"\n执行 PPO 更新（{len(agent.states)} 步数据）…")
        agent.update()
