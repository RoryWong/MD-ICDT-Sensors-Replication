"""Check training progress of all models."""
import os, json, sys

for name in ['tapdt', 'cgdt', 'cql']:
    log_p = f'outputs_new/{name}/train_log.json'
    cfg_p = f'outputs_new/{name}/train_config.json'
    pth_dir = f'outputs_new/{name}'

    if not os.path.isdir(pth_dir):
        print(f'{name}: no output dir')
        continue

    pth_files = [f for f in os.listdir(pth_dir) if f.endswith('.pth')]
    if os.path.exists(log_p):
        with open(log_p) as f:
            data = json.load(f)
        if isinstance(data, list) and data:
            best = max(data, key=lambda x: x.get('val_acc', 0))
            last = data[-1]
            print(f'\n=== {name} ({len(data)} epochs) ===')
            print(f'  Best:  epoch={best["epoch"]}, train_acc={best.get("train_acc","N/A"):.4f}, val_acc={best.get("val_acc","N/A"):.4f}')
            print(f'  Last:  epoch={last["epoch"]}, train_acc={last.get("train_acc","N/A"):.4f}, val_acc={last.get("val_acc","N/A"):.4f}')
            if 'train_acc' in best and 'val_acc' in best:
                gap = best['train_acc'] - best['val_acc']
                if gap > 0.05:
                    print(f'  Train-Val gap @ best: {gap:.4f} [WARNING: OVERFITTING]')
                else:
                    print(f'  Train-Val gap @ best: {gap:.4f} [OK]')
        elif isinstance(data, dict):
            filtered = {k: v for k, v in data.items() if k != 'seeds_results'}
            print(f'{name}: {json.dumps(filtered, default=str)[:300]}')
    elif pth_files:
        print(f'{name}: models={pth_files} (no training log)')
    else:
        print(f'{name}: training in progress (no .pth yet)')

# Check for online RL models
for name in ['dqn', 'ppo']:
    p = f'outputs_new/{name}_final.pth'
    hist_p = f'outputs_new/{name}_history.json'
    if os.path.exists(p):
        size_kb = os.path.getsize(p) / 1024
        extra = ''
        if os.path.exists(hist_p):
            with open(hist_p) as f:
                hist = json.load(f)
            if 'eval_accuracies' in hist and hist['eval_accuracies']:
                extra = f', final_eval_acc={hist["eval_accuracies"][-1]:.4f}'
        print(f'\n{name}: model saved ({size_kb:.0f} KB){extra}')
    elif os.path.exists(hist_p):
        print(f'\n{name}: history exists, model not yet saved')
    else:
        print(f'\n{name}: training...')
