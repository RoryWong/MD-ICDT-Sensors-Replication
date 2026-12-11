"""Evaluate all trained models on the held-out test set."""
import os, sys, json, argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from dataset import build_dataset, ALL_STATE_FEATURES, SERVICE_TYPE_MAP, NUM_ACTIONS, NUM_TASKS
from model_pdt import TAPDT
from model_cql import CQLAgent
from model_cgdt import build_cgdt


def evaluate_tapdt(model_path, test_csv, device):
    """Evaluate TA-PDT model on test set."""
    train_ds, val_ds, stats = build_dataset(
        csv_path=test_csv,
        seq_len=20, gamma=1.0,
        filter_strategy='top_pct', top_pct=1.0,
        val_ratio=0.0,
    )
    # val_ratio=0.0: train_ds gets all-but-5 episodes, val_ds gets 5 (1/task)
    # Use train_ds for evaluation since it has the vast majority of data
    ds = train_ds
    loader = DataLoader(ds, batch_size=256, shuffle=False)

    model = TAPDT(hidden_dim=256, num_layers=6, num_heads=8,
                  ffn_dim=1024, dropout=0.1, seq_len=20, max_rtg=50.0).to(device)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    if 'model_state' in ckpt:
        model.load_state_dict(ckpt['model_state'])
    elif 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    correct, total = 0, 0
    per_task_correct = {i: 0 for i in range(5)}
    per_task_total = {i: 0 for i in range(5)}

    with torch.no_grad():
        for batch in loader:
            states = batch['states'].to(device)
            actions = batch['actions'].to(device)
            mask = batch['mask'].to(device)
            task_ids = batch['task_id'].to(device)
            rtg = batch['rtg'].to(device)

            logits = model(task_ids, states, actions, rtg)
            preds = logits[:, -1, :].argmax(dim=1)
            targets = actions[:, -1]

            valid = mask[:, -1]
            preds = preds[valid]
            targets = targets[valid]
            tids = task_ids[valid]

            correct += (preds == targets).sum().item()
            total += len(preds)

            for i in range(5):
                task_mask = (tids == i)
                per_task_correct[i] += ((preds[task_mask] == targets[task_mask]).sum().item())
                per_task_total[i] += task_mask.sum().item()

    acc = correct / total if total > 0 else 0
    return acc, per_task_correct, per_task_total


def evaluate_cql(model_path, test_csv, device):
    """Evaluate CQL model on test set."""
    train_ds, val_ds, _ = build_dataset(
        csv_path=test_csv,
        seq_len=20, gamma=0.99,
        filter_strategy='top_pct', top_pct=1.0,
        val_ratio=0.0,
    )
    ds = train_ds
    loader = DataLoader(ds, batch_size=256, shuffle=False)

    agent = CQLAgent(hidden_dim=256, device=str(device))
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    agent.q_net.load_state_dict(ckpt['q_net'])
    agent.q_net.eval()

    correct, total = 0, 0
    per_task_correct = {i: 0 for i in range(5)}
    per_task_total = {i: 0 for i in range(5)}

    with torch.no_grad():
        for batch in loader:
            states = batch['states'].to(device)
            actions = batch['actions'].to(device)
            mask = batch['mask'].to(device)
            task_ids = batch['task_id'].to(device)

            s = states[:, -1, :]
            q1, q2 = agent.q_net(s)
            q_min = torch.min(q1, q2)
            preds = q_min.argmax(dim=1)
            targets = actions[:, -1]

            valid = mask[:, -1]
            preds = preds[valid]
            targets = targets[valid]
            tids = task_ids[valid]

            correct += (preds == targets).sum().item()
            total += len(preds)

            for i in range(5):
                task_mask = (tids == i)
                per_task_correct[i] += ((preds[task_mask] == targets[task_mask]).sum().item())
                per_task_total[i] += task_mask.sum().item()

    acc = correct / total if total > 0 else 0
    return acc, per_task_correct, per_task_total


def evaluate_cgdt(model_path, test_csv, device, mode='loss_fusion'):
    """Evaluate CGDT model on test set."""
    train_ds, val_ds, _ = build_dataset(
        csv_path=test_csv,
        seq_len=20, gamma=1.0,
        filter_strategy='top_pct', top_pct=1.0,
        val_ratio=0.0,
    )
    ds = train_ds
    loader = DataLoader(ds, batch_size=256, shuffle=False)

    model = build_cgdt(mode=mode, hidden_dim=256, num_layers=6, num_heads=8,
                       ffn_dim=1024, dropout=0.1, seq_len=20).to(device)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    if 'model_state' in ckpt:
        model.load_state_dict(ckpt['model_state'])
    elif 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    correct, total = 0, 0
    per_task_correct = {i: 0 for i in range(5)}
    per_task_total = {i: 0 for i in range(5)}

    with torch.no_grad():
        for batch in loader:
            states = batch['states'].to(device)
            actions = batch['actions'].to(device)
            mask = batch['mask'].to(device)
            task_ids = batch['task_id'].to(device)
            rtg = batch['rtg'].to(device)

            logits = model(task_ids, states, actions, rtg)
            preds = logits[:, -1, :].argmax(dim=1)
            targets = actions[:, -1]

            valid = mask[:, -1]
            preds = preds[valid]
            targets = targets[valid]
            tids = task_ids[valid]

            correct += (preds == targets).sum().item()
            total += len(preds)

            for i in range(5):
                task_mask = (tids == i)
                per_task_correct[i] += ((preds[task_mask] == targets[task_mask]).sum().item())
                per_task_total[i] += task_mask.sum().item()

    acc = correct / total if total > 0 else 0
    return acc, per_task_correct, per_task_total


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_csv', type=str,
                        default='../maritime_sim_V6/test_data_clean.csv')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    SERVICE_NAMES = ['video_streaming', 'voice_call', 'sensor_data',
                     'file_transfer', 'safety_message']

    # ── TA-PDT ──
    print('\n' + '=' * 60)
    print('Evaluating TA-PDT...')
    tapdt_acc, tapdt_tc, tapdt_tt = evaluate_tapdt(
        'outputs_round2/tapdt_best.pth', args.test_csv, device)
    print(f'TA-PDT Overall Accuracy: {tapdt_acc:.4f} ({tapdt_acc*100:.2f}%)')
    for i in range(5):
        if tapdt_tt[i] > 0:
            print(f'  {SERVICE_NAMES[i]:20s}: {tapdt_tc[i]}/{tapdt_tt[i]} = {tapdt_tc[i]/tapdt_tt[i]*100:.2f}%')

    # ── CGDT ──
    print('\n' + '=' * 60)
    print('Evaluating CGDT...')
    cgdt_acc, cgdt_tc, cgdt_tt = evaluate_cgdt(
        'outputs_round2_cgdt/cgdt_loss_fusion_best.pth', args.test_csv, device)
    print(f'CGDT Overall Accuracy: {cgdt_acc:.4f} ({cgdt_acc*100:.2f}%)')
    for i in range(5):
        if cgdt_tt[i] > 0:
            print(f'  {SERVICE_NAMES[i]:20s}: {cgdt_tc[i]}/{cgdt_tt[i]} = {cgdt_tc[i]/cgdt_tt[i]*100:.2f}%')

    # ── CQL ──
    cql_final = 'outputs_round2_cql/cql_final.pth'
    if os.path.exists(cql_final):
        print('\n' + '=' * 60)
        print('Evaluating CQL...')
        cql_acc, cql_tc, cql_tt = evaluate_cql(
            cql_final, args.test_csv, device)
        print(f'CQL Overall Accuracy: {cql_acc:.4f} ({cql_acc*100:.2f}%)')
        for i in range(5):
            if cql_tt[i] > 0:
                print(f'  {SERVICE_NAMES[i]:20s}: {cql_tc[i]}/{cql_tt[i]} = {cql_tc[i]/cql_tt[i]*100:.2f}%')

    # ── Summary ──
    print('\n' + '=' * 60)
    print('SUMMARY - Test Set Accuracy')
    print('=' * 60)
    header = f'{"Model":12s} {"Overall":>10s}'
    for s in ['Video', 'Voice', 'Sensor', 'File', 'Safety']:
        header += f'  {s:>8s}'
    print(header)
    print('-' * 90)

    row_tapdt = f'{tapdt_acc*100:.2f}%'
    for i in range(5):
        row_tapdt += f'  {tapdt_tc[i]/tapdt_tt[i]*100:.2f}%' if tapdt_tt[i] > 0 else '  N/A'
    print(f'{"TA-PDT":12s} {row_tapdt}')

    row_cgdt = f'{cgdt_acc*100:.2f}%'
    for i in range(5):
        row_cgdt += f'  {cgdt_tc[i]/cgdt_tt[i]*100:.2f}%' if cgdt_tt[i] > 0 else '  N/A'
    print(f'{"CGDT":12s} {row_cgdt}')

    if os.path.exists(cql_final):
        row_cql = f'{cql_acc*100:.2f}%'
        for i in range(5):
            row_cql += f'  {cql_tc[i]/cql_tt[i]*100:.2f}%' if cql_tt[i] > 0 else '  N/A'
        print(f'{"CQL":12s} {row_cql}')
