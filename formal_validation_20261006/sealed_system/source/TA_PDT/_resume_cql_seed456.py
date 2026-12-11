"""
_resume_cql_seed456.py — Resume CQL seed_456 training from step 85000
Loads the checkpoint at step 85000 and continues to step 100000.
"""
import os, sys
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from dataset import build_dataset, get_dataloaders
from model_cql import CQLAgent

CSV_PATH = 'train_data_new.csv'
OUTPUT_DIR = os.path.join('outputs_new', 'cql', 'seed_456')
CHECKPOINT = os.path.join(OUTPUT_DIR, 'cql_step085000.pth')
MAX_STEPS = 100000
RESUME_FROM = 85000
SAVE_INTERVAL = 5000
LOG_INTERVAL = 100
BATCH_SIZE = 256
HIDDEN_DIM = 128   # CQL default config
LR = 3e-4
GAMMA = 0.99
CQL_ALPHA = 1.0
TAU = 0.005
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def infer_hidden_dim(state_dict):
    """Infer hidden_dim from q_net state dict."""
    for key in state_dict:
        if 'fusion.0.weight' in key:
            return state_dict[key].shape[0]
    return HIDDEN_DIM  # fallback


def main():
    print(f"Device: {DEVICE}")
    print(f"Loading checkpoint: {CHECKPOINT}")
    print(f"Resuming from step {RESUME_FROM} -> {MAX_STEPS}")

    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)

    # Infer hidden_dim from checkpoint
    hidden_dim = infer_hidden_dim(ckpt['q_net'])
    print(f"Inferred hidden_dim: {hidden_dim}")

    agent = CQLAgent(
        hidden_dim=hidden_dim, lr=LR, gamma=GAMMA,
        cql_alpha=CQL_ALPHA, tau=TAU, device=DEVICE,
    )
    agent.q_net.load_state_dict(ckpt['q_net'])
    agent.q_target.load_state_dict(ckpt['q_target'])
    agent._step = ckpt.get('step', RESUME_FROM)
    print(f"Agent restored. Starting from step {agent._step}")

    # Rebuild data loader
    train_ds, val_ds, stats = build_dataset(
        csv_path=CSV_PATH, seq_len=20, gamma=GAMMA,
        filter_strategy='top_pct', top_pct=1.0, val_ratio=0.1,
    )
    train_loader, val_loader = get_dataloaders(train_ds, val_ds, batch_size=BATCH_SIZE)
    data_iter = iter(train_loader)

    global_step = RESUME_FROM
    while global_step < MAX_STEPS:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        metrics = agent.train_step(batch)
        global_step += 1

        if global_step % LOG_INTERVAL == 0:
            print(f"[Resume] Step {global_step:6d}/{MAX_STEPS} | "
                  f"Total: {metrics['cql/total_loss']:.4f}  "
                  f"Bellman: {metrics['cql/bellman_loss']:.4f}  "
                  f"CQL: {metrics['cql/cql_loss']:.4f}")

        if global_step % SAVE_INTERVAL == 0:
            path = os.path.join(OUTPUT_DIR, f'cql_step{global_step:06d}.pth')
            agent.save(path)

    agent.save(os.path.join(OUTPUT_DIR, 'cql_final.pth'))
    print(f"\n[DONE] CQL seed_456 training completed.")


if __name__ == '__main__':
    main()
