"""
train_online_baselines.py — 训练在线 DQN/PPO 基线
==================================================
独立脚本：在 MaritimeNetworkEnv 上训练 DQN 和 PPO 智能体。

用法:
    python train_online_baselines.py --method dqn --csv train_data_new.csv
    python train_online_baselines.py --method ppo --csv train_data_new.csv
    python train_online_baselines.py --method all --csv train_data_new.csv
"""

import os, sys, argparse, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmarks.baselines.online_rl.env import MaritimeNetworkEnv, MaritimeBatchEvaluator
from benchmarks.baselines.online_rl.dqn import DQNAgent, train_dqn
from benchmarks.baselines.online_rl.ppo import PPOAgent, train_ppo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default='all',
                        choices=['dqn', 'ppo', 'all'])
    parser.add_argument('--csv', type=str, default='train_data_new.csv')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练 epoch 数（每个 epoch = 1 个 episode）')
    parser.add_argument('--output', type=str, default='outputs_new')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'auto'
                          else args.device if args.device != 'auto' else 'cpu')
    print(f"[online_train] Device: {device}")

    os.makedirs(args.output, exist_ok=True)

    # ── DQN ────────────────────────────────────────────────
    if args.method in ('dqn', 'all'):
        print(f"\n{'='*60}")
        print("  训练 DQN")
        print(f"{'='*60}")

        env = MaritimeNetworkEnv(args.csv, seed=args.seed)
        agent = DQNAgent(
            state_dim=9, num_actions=5,
            hidden_dims=(256, 256),
            lr=3e-4, gamma=0.99,
            epsilon_start=1.0, epsilon_end=0.05,
            epsilon_decay=0.995,
            target_update_freq=100, tau=0.005,
            buffer_size=100000, batch_size=64,
            use_double_dqn=True, use_service_type=True,
            device=str(device),
        )

        t0 = time.time()
        history = train_dqn(agent, env, num_episodes=args.epochs,
                           eval_interval=20, verbose=True)
        elapsed = time.time() - t0
        print(f"[DQN] 训练完成，耗时: {elapsed:.0f}s")

        dqn_path = os.path.join(args.output, 'dqn_final.pth')
        agent.save(dqn_path)

        # 保存训练历史
        with open(os.path.join(args.output, 'dqn_history.json'), 'w') as f:
            json.dump({k: [float(x) if isinstance(x, (np.floating, np.integer)) else x
                           for x in v]
                       for k, v in history.items()}, f, indent=2)

    # ── PPO ────────────────────────────────────────────────
    if args.method in ('ppo', 'all'):
        print(f"\n{'='*60}")
        print("  训练 PPO")
        print(f"{'='*60}")

        env = MaritimeNetworkEnv(args.csv, seed=args.seed)
        agent = PPOAgent(
            state_dim=9, num_actions=5,
            hidden_dims=(256, 256),
            lr=3e-4, gamma=0.99, gae_lambda=0.95,
            clip_epsilon=0.2, c1=0.5, c2=0.01,
            update_epochs=10, batch_size=64,
            horizon=512, use_service_type=True,
            device=str(device),
        )

        t0 = time.time()
        history = train_ppo(agent, env, num_episodes=args.epochs,
                           eval_interval=20, verbose=True)
        elapsed = time.time() - t0
        print(f"[PPO] 训练完成，耗时: {elapsed:.0f}s")

        ppo_path = os.path.join(args.output, 'ppo_final.pth')
        agent.save(ppo_path)

        with open(os.path.join(args.output, 'ppo_history.json'), 'w') as f:
            json.dump({k: [float(x) if isinstance(x, (np.floating, np.integer)) else x
                           for x in v]
                       for k, v in history.items()}, f, indent=2)

    print(f"\n[online_train] 全部完成！模型保存在: {args.output}/")


if __name__ == '__main__':
    main()
