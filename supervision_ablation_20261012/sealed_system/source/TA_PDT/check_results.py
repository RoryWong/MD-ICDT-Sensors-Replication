"""Check training results from all models."""
import json, os, glob

for name, dname in [('TA-PDT', 'outputs_round2'), ('CGDT', 'outputs_round2_cgdt'), ('CQL', 'outputs_round2_cql')]:
    print(f'=== {name} ===')
    files = os.listdir(dname)
    print(f'  Files: {files}')

    # Check for model files
    for f in files:
        if f.endswith('.pth'):
            size_kb = os.path.getsize(os.path.join(dname, f)) / 1024
            print(f'  Model: {f} ({size_kb:.0f} KB)')

    log_path = os.path.join(dname, 'train_log.json')
    if os.path.exists(log_path):
        with open(log_path) as fh:
            d = json.load(fh)
        if isinstance(d, list):
            # Per-epoch log
            best = max(d, key=lambda x: x.get('val_acc', 0))
            last = d[-1]
            print(f'  Total Epochs: {len(d)}')
            print(f'  Best Val Acc: {best.get("val_acc", "N/A"):.4f} @ Epoch {best.get("epoch", "?")}')
            print(f'  Final Val Acc: {last.get("val_acc", "N/A"):.4f} @ Epoch {last.get("epoch", "?")}')
        else:
            print(f'  Best Val Acc: {d.get("best_val_acc", "N/A")}')
            print(f'  Best Epoch: {d.get("best_epoch", "N/A")}')
            print(f'  Total Epochs: {d.get("epoch", "N/A")}')
            if 'seeds_results' in d:
                print(f'  Seeds Results: {d["seeds_results"]}')
    print()
