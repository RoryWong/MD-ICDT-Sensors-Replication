"""
analyze_results.py — Comprehensive Experiment Analysis & Visualization
======================================================================
Evaluates all trained models across multiple test scenarios, generates
publication-quality figures, and outputs an analysis report.

Usage:
  python analyze_results.py
"""

import os, sys, json, argparse, time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import load_csv, ALL_STATE_FEATURES, compute_statistics, normalize_state, compute_rtg
from model_pdt import TAPDT
from model_cql import CQLAgent
from model_cgdt import build_cgdt
from benchmarks.ablation.ablated_models import build_ablation_model

NETWORK_NAMES = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
NUM_ACTIONS = 5
SERVICE_NAMES = ['video_streaming', 'voice_call', 'sensor_data', 'file_transfer', 'safety_message']

# ── Plot settings (English only to avoid Unicode issues) ──
plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 12,
    'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'figure.dpi': 150, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
})
COLORS = ['#2196F3', '#FF9800', '#4CAF50', '#F44336', '#9C27B0', '#00BCD4',
          '#795548', '#607D8B', '#E91E63', '#3F51B5']


def compute_reward(tput, lat, plr, avail, net_name='LTE', service_type_str='video_streaming'):
    """Compute reward using unified RewardCalculator from maritime_sim_V6.

    v2.0修复: 不再使用简化版0.4/0.3/0.3公式，与训练完全一致。
    """
    if not avail:
        return -1.0
    # Import here to avoid circular imports
    import os, sys
    _sim_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'maritime_sim_V6')
    if _sim_dir not in sys.path:
        sys.path.insert(0, _sim_dir)
    from reward_function import RewardCalculator, ServiceType

    svc_map = {
        'video_streaming': ServiceType.VIDEO_STREAMING,
        'voice_call': ServiceType.VOICE_CALL,
        'sensor_data': ServiceType.SENSOR_DATA,
        'file_transfer': ServiceType.FILE_TRANSFER,
        'safety_message': ServiceType.SAFETY_MESSAGE,
    }
    svc_enum = svc_map.get(service_type_str, ServiceType.FILE_TRANSFER)
    qos = {
        'throughput_mbps': tput, 'latency_ms': lat,
        'packet_loss_rate': plr, 'snr_db': -5.0,  # fallback SNR
        'availability': avail,
    }
    calc = RewardCalculator(svc_enum)
    return calc.calculate_reward(qos, network_name=net_name)


@dataclass
class EvalMetrics:
    method: str
    category: str
    overall_acc: float
    per_service_acc: Dict[str, float]
    avg_tput: float
    avg_lat: float
    avg_plr: float
    avg_reward: float
    switch_rate: float
    n_params: int
    n_samples: int


def load_offline_model(name, path, device):
    """Load an offline RL model from checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get('config', {})

    # Read hidden_dim from checkpoint: try config, then infer from state dict
    hd = cfg.get('hidden_dim', None)
    if hd is None:
        # Infer from checkpoint weights
        state_dict = ckpt.get('model_state', ckpt.get('model_state_dict', ckpt.get('q_net', {})))
        # For CQL: look at q1.0.weight shape (out_features = 512, in_features = hidden_dim)
        if name == 'cql':
            for key in ['q1.0.weight', 'q2.0.weight']:
                if key in state_dict:
                    hd = state_dict[key].shape[1]  # in_features = hidden_dim
                    break
        if hd is None:
            for key in state_dict:
                if 'fusion.0.weight' in key or ('0.weight' in key and 'embed' in key.lower()):
                    hd = state_dict[key].shape[0]
                    break
        if hd is None:
            hd = 128  # fallback
    print(f"    [DEBUG] hidden_dim={hd} for {name}")

    if name == 'tapdt':
        model = TAPDT(
            hidden_dim=hd, num_layers=cfg.get('num_layers', 4),
            num_heads=cfg.get('num_heads', 8), ffn_dim=cfg.get('ffn_dim', 512),
            seq_len=20, dropout=cfg.get('dropout', 0.3), max_rtg=cfg.get('max_rtg', 50.0),
        ).to(device)
        model.load_state_dict(ckpt.get('model_state', ckpt.get('model_state_dict', ckpt)))
    elif name == 'cgdt':
        mode = cfg.get('cgdt_mode', 'loss_fusion')
        model = build_cgdt(
            mode=mode, hidden_dim=hd, num_layers=cfg.get('num_layers', 4),
            num_heads=cfg.get('num_heads', 8), ffn_dim=cfg.get('ffn_dim', 512),
            seq_len=20, dropout=cfg.get('dropout', 0.3), lambda_critic=cfg.get('lambda_critic', 0.5),
        ).to(device)
        model.load_state_dict(ckpt['model_state'])
    elif name == 'cql':
        model = CQLAgent(hidden_dim=hd, device=str(device))
        model.load(path)
    elif name in ('vanilla_dt', 'wo_physics_embed', 'wo_task_prompt', 'wo_traj_filter', 'full'):
        model = build_ablation_model(name, **{
            'hidden_dim': hd, 'num_layers': cfg.get('num_layers', 4),
            'num_heads': cfg.get('num_heads', 8), 'ffn_dim': cfg.get('ffn_dim', 512),
            'seq_len': 20, 'dropout': cfg.get('dropout', 0.3),
            'max_rtg': cfg.get('max_rtg', 50.0),
        }).to(device)
        model.load_state_dict(ckpt.get('model_state', ckpt))
    else:
        raise ValueError(f"Unknown model: {name}")

    # CQLAgent doesn't inherit from nn.Module, so it has no eval()
    if hasattr(model, 'eval'):
        model.eval()
    return model


def evaluate_offline_model(model, model_type, df_test, test_eps, stats, device, seq_len=20):
    """Evaluate one offline RL model on test data."""
    all_preds, all_targets, all_svcs = [], [], []
    tputs, lats, plrs, rewards = [], [], [], []
    n_switches, n_valid = 0, 0
    total_duration_s = 0.0

    for ep_id in test_eps:
        group = df_test[df_test['episode'] == ep_id].sort_values('timestep').reset_index(drop=True)
        T = len(group)
        if T < 2:
            continue

        if 'time_s' in group.columns:
            t_vals = group['time_s'].values.astype(float)
            total_duration_s += float(t_vals[-1] - t_vals[0]) + 2.0
        else:
            total_duration_s += T * 2.0

        raw_states = group[ALL_STATE_FEATURES].values.astype(np.float32)
        normed = np.stack([normalize_state(raw_states[t], stats) for t in range(T)])
        rtg_full = compute_rtg(group['reward'].values.astype(np.float32))
        task_id = int(group['task_id'].iloc[0]) if 'task_id' in group.columns else 0
        svc = str(group['service_type'].iloc[0]) if 'service_type' in group.columns else 'video_streaming'
        prev_action = -1

        for t in range(T):
            t_start = max(0, t - seq_len + 1)
            ctx_len = t - t_start + 1
            pad_len = seq_len - ctx_len

            s_ctx = normed[t_start:t + 1]
            rtg_ctx = rtg_full[t_start:t + 1]
            if pad_len > 0:
                s_ctx = np.concatenate([np.zeros((pad_len, 9)), s_ctx], axis=0)
                rtg_ctx = np.concatenate([np.zeros(pad_len), rtg_ctx], axis=0)

            states_t = torch.from_numpy(s_ctx).float().unsqueeze(0).to(device)
            rtg_t = torch.from_numpy(rtg_ctx).float().unsqueeze(0).unsqueeze(-1).to(device)
            task_id_t = torch.tensor([task_id], dtype=torch.long).to(device)

            gt_actions = group['action'].values[t_start:t + 1].astype(np.int64)
            if pad_len > 0:
                gt_actions = np.concatenate([np.full(pad_len, NUM_ACTIONS), gt_actions])
            gt_actions[-1] = NUM_ACTIONS
            actions_t = torch.from_numpy(gt_actions).long().unsqueeze(0).to(device)

            with torch.no_grad():
                if model_type == 'cql':
                    # CQL: use select_action with single state
                    pred = model.select_action(states_t[0, -1, :])
                elif model_type in ('tapdt', 'cgdt') or 'dt' in model_type.lower() or model_type.startswith('wo_'):
                    logits = model(task_id_t, states_t, actions_t, rtg_t)
                    pred = int(logits[0, -1, :].argmax().item())
                else:
                    pred = model.select_action(states_t[0, -1, :])

            target = int(group['action'].iloc[t])
            all_preds.append(pred)
            all_targets.append(target)
            all_svcs.append(svc)

            row = group.iloc[t]
            net = NETWORK_NAMES[pred]
            tput = float(row.get(f'{net}_throughput_mbps', 0))
            lat = float(row.get(f'{net}_latency_ms', 9999))
            plr = float(row.get(f'{net}_packet_loss_rate', 1.0))
            avail = float(row.get(f'{net}_availability', 0)) > 0.5

            if not avail:
                tput, lat, plr = 0.0, 9999.0, 1.0

            tputs.append(tput)
            lats.append(lat)
            plrs.append(plr)
            rewards.append(compute_reward(tput, lat, plr, avail,
                                          net_name=net, service_type_str=svc))

            if prev_action >= 0 and pred != prev_action:
                n_switches += 1
            prev_action = pred
            n_valid += 1

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    per_svc_acc = {}
    for svc_name in SERVICE_NAMES:
        mask = np.array([s == svc_name for s in all_svcs])
        if mask.sum() > 0:
            per_svc_acc[svc_name] = float((all_preds[mask] == all_targets[mask]).mean())

    return EvalMetrics(
        method=model_type.upper(), category='offline_rl',
        overall_acc=float((all_preds == all_targets).mean()),
        per_service_acc=per_svc_acc,
        avg_tput=float(np.mean(tputs)), avg_lat=float(np.mean(lats)),
        avg_plr=float(np.mean(plrs)), avg_reward=float(np.mean(rewards)),
        switch_rate=n_switches / max(total_duration_s / 3600.0, 1e-6),
        n_params=sum(p.numel() for p in model.parameters()) if hasattr(model, 'parameters') else
                 (sum(p.numel() for p in model.q_net.parameters()) if hasattr(model, 'q_net') else 0),
        n_samples=n_valid,
    )


# ================================================================
# Figure Generation
# ================================================================

def plot_accuracy_comparison(results: List[EvalMetrics], output_path: str, title: str = "Network Selection Accuracy Comparison"):
    """Bar chart: overall accuracy by method."""
    fig, ax = plt.subplots(figsize=(12, 5))
    methods = [r.method for r in results]
    accs = [r.overall_acc * 100 for r in results]
    cats = [r.category for r in results]

    cat_colors = {'offline_rl': '#2196F3', 'online_rl': '#FF9800',
                  'non_learning': '#9E9E9E', 'ablation': '#F44336', 'random': '#607D8B'}
    bar_colors = [cat_colors.get(c, '#999999') for c in cats]

    bars = ax.bar(range(len(methods)), accs, color=bar_colors, edgecolor='white', linewidth=0.5)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(title)
    ax.set_ylim(0, 105)
    ax.axhline(y=20, color='gray', linestyle='--', alpha=0.3, label='Random baseline')

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # Legend for categories
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=v, label=k.replace('_', ' ').title()) for k, v in cat_colors.items()]
    ax.legend(handles=legend_elements, loc='lower right')

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"  Figure saved: {output_path}")


def plot_per_service_heatmap(results: List[EvalMetrics], output_path: str):
    """Heatmap: accuracy per service type per method."""
    methods = [r.method for r in results]
    services = SERVICE_NAMES
    data = np.zeros((len(methods), len(services)))

    for i, r in enumerate(results):
        for j, svc in enumerate(services):
            data[i, j] = r.per_service_acc.get(svc, 0) * 100

    fig, ax = plt.subplots(figsize=(10, max(5, len(methods) * 0.5)))
    im = ax.imshow(data, cmap='YlOrRd', aspect='auto', vmin=0, vmax=100)

    ax.set_xticks(range(len(services)))
    ax.set_xticklabels([s.replace('_', '\n') for s in services])
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)

    for i in range(len(methods)):
        for j in range(len(services)):
            text_color = 'white' if data[i, j] < 60 else 'black'
            ax.text(j, i, f'{data[i, j]:.1f}', ha='center', va='center', fontsize=8, color=text_color)

    ax.set_title('Per-Service Accuracy (%)')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"  Figure saved: {output_path}")


def plot_qos_radar(results: List[EvalMetrics], output_path: str):
    """Radar chart: QoS metrics for top methods."""
    # Select top offline + baselines
    top_methods = [r for r in results if r.category in ('offline_rl', 'online_rl', 'non_learning')][:6]

    metrics_names = ['Throughput', 'Latency\n(lower=better)', 'Packet Loss\n(lower=better)', 'Reward', 'Switch Rate\n(lower=better)']
    n_metrics = len(metrics_names)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for i, r in enumerate(top_methods):
        # Normalize each metric to [0,1] across methods for radar
        all_tputs = [m.avg_tput for m in top_methods]
        all_lats = [m.avg_lat for m in top_methods]
        all_plrs = [m.avg_plr for m in top_methods]
        all_rewards = [m.avg_reward for m in top_methods]
        all_switches = [m.switch_rate for m in top_methods]

        values = [
            r.avg_tput / max(all_tputs) if max(all_tputs) > 0 else 0,
            1 - r.avg_lat / max(all_lats) if max(all_lats) > 0 else 0,  # invert
            1 - r.avg_plr / max(all_plrs) if max(all_plrs) > 0 else 0,  # invert
            max(0, r.avg_reward),  # reward can be negative
            1 - r.switch_rate / max(all_switches) if max(all_switches) > 0 else 0,  # invert
        ]
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=r.method, color=COLORS[i])
        ax.fill(angles, values, alpha=0.1, color=COLORS[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_names, fontsize=8)
    ax.set_title('QoS Metrics Radar Comparison')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"  Figure saved: {output_path}")


def plot_ablation_waterfall(results: List[EvalMetrics], output_path: str):
    """Waterfall chart showing contribution of each component."""
    ablation_order = ['VANILLA_DT', 'WO_TASK_PROMPT', 'WO_PHYSICS_EMBED', 'TAPDT']
    abl_results = {r.method.upper(): r for r in results if r.method.upper() in ablation_order}

    if len(abl_results) < 2:
        print("  [WARN] Not enough ablation results for waterfall plot")
        return

    vanilla_acc = abl_results.get('VANILLA_DT', list(abl_results.values())[0]).overall_acc * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    components = []
    values = []
    cumulative = vanilla_acc

    components.append('Vanilla DT')
    values.append(vanilla_acc)

    if 'WO_TASK_PROMPT' in abl_results:
        gain = abl_results['WO_TASK_PROMPT'].overall_acc * 100 - vanilla_acc
        components.append('+ Physics\nEmbedding')
        values.append(gain)

    if 'WO_PHYSICS_EMBED' in abl_results:
        gain = abl_results['TAPDT'].overall_acc * 100 - abl_results.get('WO_PHYSICS_EMBED', abl_results.get('WO_TASK_PROMPT')).overall_acc * 100
        components.append('+ Task\nPrompt')
        values.append(gain)

    components.append('+ Traj Filter\n(Full TA-PDT)')
    if 'TAPDT' in abl_results:
        prev = max([abl_results.get(k, abl_results.get('VANILLA_DT')).overall_acc * 100
                     for k in ['WO_PHYSICS_EMBED', 'WO_TASK_PROMPT']])
        values.append(abl_results['TAPDT'].overall_acc * 100 - prev)
    else:
        values.append(0)

    # Build waterfall
    bottoms = [0]
    running = vanilla_acc
    for v in values[1:]:
        bottoms.append(running)
        running += v

    colors_bar = ['#607D8B'] + ['#4CAF50' if v > 0 else '#F44336' for v in values[1:]]

    bars = ax.bar(components, values, bottom=bottoms, color=colors_bar, edgecolor='white', linewidth=1)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Ablation Study: Component Contribution to Accuracy')

    # Annotate
    for bar, val, bottom in zip(bars, values, bottoms):
        if abs(val) > 0.1:
            y_pos = bottom + val / 2
            ax.text(bar.get_x() + bar.get_width()/2, y_pos, f'{val:+.1f}%',
                    ha='center', va='center', fontweight='bold', color='white' if abs(val) > 2 else 'black')

    # Show final accuracy
    final_acc = running
    ax.axhline(y=final_acc, color='#2196F3', linestyle='--', alpha=0.5, label=f'TA-PDT Full: {final_acc:.1f}%')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"  Figure saved: {output_path}")


def plot_generalization(results_dict: Dict[str, List[EvalMetrics]], output_path: str):
    """Grouped bar chart: accuracy across different test scenarios."""
    scenarios = list(results_dict.keys())
    methods_of_interest = ['TAPDT', 'CGDT', 'CQL']

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(scenarios))
    width = 0.25

    for i, method in enumerate(methods_of_interest):
        accs = []
        for scenario in scenarios:
            found = [r for r in results_dict[scenario] if r.method == method]
            accs.append(found[0].overall_acc * 100 if found else 0)
        bars = ax.bar(x + i * width, accs, width, label=method, color=COLORS[i], edgecolor='white')
        for bar, acc in zip(bars, accs):
            if acc > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f'{acc:.1f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

    ax.set_xticks(x + width)
    ax.set_xticklabels([s.replace('_', '\n') for s in scenarios])
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Generalization Across Test Scenarios')
    ax.legend()
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"  Figure saved: {output_path}")


# ================================================================
# Report Generation
# ================================================================

def generate_report(all_results: Dict[str, List[EvalMetrics]], report_dir: str):
    """Generate a comprehensive markdown analysis report."""
    os.makedirs(report_dir, exist_ok=True)

    report_path = os.path.join(report_dir, 'experiment_analysis_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Experiment Analysis Report\n\n")
        f.write(f"> Auto-generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        for scenario, results in all_results.items():
            f.write(f"## Scenario: {scenario}\n\n")

            # Accuracy table
            f.write("### Accuracy\n\n")
            f.write("| Method | Category | Overall | Video | Voice | Sensor | File | Safety |\n")
            f.write("|--------|----------|--------|-------|-------|--------|------|--------|\n")
            for r in sorted(results, key=lambda x: x.overall_acc, reverse=True):
                f.write(f"| {r.method} | {r.category} | {r.overall_acc:.4f} | "
                        f"{r.per_service_acc.get('video_streaming', 0):.4f} | "
                        f"{r.per_service_acc.get('voice_call', 0):.4f} | "
                        f"{r.per_service_acc.get('sensor_data', 0):.4f} | "
                        f"{r.per_service_acc.get('file_transfer', 0):.4f} | "
                        f"{r.per_service_acc.get('safety_message', 0):.4f} |\n")
            f.write("\n")

            # QoS table
            f.write("### QoS Metrics\n\n")
            f.write("| Method | Tput(Mbps) | Lat(ms) | PLR | Reward | Switch |\n")
            f.write("|--------|-----------|---------|-----|--------|--------|\n")
            for r in sorted(results, key=lambda x: x.avg_reward, reverse=True):
                f.write(f"| {r.method} | {r.avg_tput:.2f} | {r.avg_lat:.2f} | "
                        f"{r.avg_plr:.4f} | {r.avg_reward:.4f} | {r.switch_rate:.4f} |\n")
            f.write("\n")

            # Key findings
            f.write("### Key Findings\n\n")
            offline = [r for r in results if r.category == 'offline_rl']
            online = [r for r in results if r.category == 'online_rl']
            non_learning = [r for r in results if r.category == 'non_learning']
            ablation = [r for r in results if r.category == 'ablation']

            if offline:
                best_offline = max(offline, key=lambda x: x.overall_acc)
                f.write(f"- Best offline RL: **{best_offline.method}** ({best_offline.overall_acc*100:.2f}%)\n")

            if ablation:
                best_ablation = max(ablation, key=lambda x: x.overall_acc)
                worst_ablation = min(ablation, key=lambda x: x.overall_acc)
                gap = (best_ablation.overall_acc - worst_ablation.overall_acc) * 100
                f.write(f"- Ablation gap (best - worst): **{gap:.2f}%**\n")

            if len(offline) >= 2:
                tapdt = [r for r in offline if r.method == 'TAPDT']
                cgdt = [r for r in offline if r.method == 'CGDT']
                if tapdt and cgdt:
                    delta = (tapdt[0].overall_acc - cgdt[0].overall_acc) * 100
                    f.write(f"- TA-PDT vs CGDT delta: **{delta:+.2f}%**\n")

            f.write("\n---\n\n")

    print(f"Report saved: {report_path}")
    return report_path


# ================================================================
# Main
# ================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='analysis_output')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'auto' else args.device)
    print(f"Device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # Define test scenarios
    test_scenarios = {
        'Standard': 'test_data_new.csv',
        'Extreme_Sea': 'test_extreme_sea.csv',
        'New_Area': 'test_new_area.csv',
        'Combined': 'test_combined.csv',
    }

    # Define models to evaluate
    model_specs = {
        'tapdt': ('tapdt', 'outputs_new/tapdt/tapdt_best.pth'),
        'cgdt': ('cgdt', 'outputs_new/cgdt/cgdt_loss_fusion_best.pth'),
        'cql': ('cql', 'outputs_new/cql/cql_step065000.pth'),
    }

    # Find ablation models
    ablation_dir = 'outputs_new/ablation'
    ablation_variants = ['vanilla_dt', 'wo_physics_embed', 'wo_task_prompt', 'wo_traj_filter']
    for variant in ablation_variants:
        best_path = os.path.join(ablation_dir, variant, 'seed_42', f'{variant}_best.pth')
        if os.path.exists(best_path):
            model_specs[variant] = (variant, best_path)

    all_scenario_results = {}

    for scenario_name, csv_path in test_scenarios.items():
        if not os.path.exists(csv_path):
            print(f"\n[SKIP] {scenario_name}: {csv_path} not found")
            continue

        print(f"\n{'='*60}")
        print(f"  Evaluating: {scenario_name} ({csv_path})")
        print(f"{'='*60}")
        df = load_csv(csv_path)
        all_eps = sorted(df['episode'].unique())
        stats_path = None
        for name, (mtype, mpath) in model_specs.items():
            candidate = os.path.join(os.path.dirname(mpath), 'norm_stats.json')
            if os.path.exists(candidate):
                stats_path = candidate
                break

        if stats_path and os.path.exists(stats_path):
            with open(stats_path) as f:
                stats = json.load(f)
            print(f"  Using norm stats: {stats_path}")
        else:
            stats = compute_statistics(df)
            print(f"  Computed norm stats from data")

        scenario_results = []
        for name, (mtype, mpath) in model_specs.items():
            if not os.path.exists(mpath):
                print(f"  [SKIP] {name}: model not found ({mpath})")
                continue

            print(f"  Evaluating {name} ({mtype})...")
            try:
                model = load_offline_model(mtype, mpath, device)
                result = evaluate_offline_model(model, mtype, df, all_eps, stats, device)
                result.method = name.upper().replace('_', ' ')
                # Determine category
                if name in ('tapdt', 'cgdt', 'cql'):
                    result.category = 'offline_rl'
                elif name in ablation_variants or name.replace('_', ' ') in [v.replace('_', ' ') for v in ablation_variants]:
                    result.category = 'ablation'
                scenario_results.append(result)
                print(f"    Acc: {result.overall_acc*100:.2f}% | "
                      f"Tput: {result.avg_tput:.1f}Mbps | Lat: {result.avg_lat:.0f}ms | "
                      f"Reward: {result.avg_reward:.4f}")
            except Exception as e:
                print(f"    ERROR: {e}")

        all_scenario_results[scenario_name] = scenario_results

        # Save per-scenario JSON
        with open(os.path.join(args.output_dir, f'results_{scenario_name.lower()}.json'), 'w') as f:
            json.dump([asdict(r) for r in scenario_results], f, indent=2)

    # ── Generate Figures ──
    if 'Standard' in all_scenario_results:
        std = all_scenario_results['Standard']
        plot_accuracy_comparison(std, os.path.join(args.output_dir, 'fig_accuracy.png'))
        plot_per_service_heatmap(std, os.path.join(args.output_dir, 'fig_per_service.png'))
        plot_qos_radar(std, os.path.join(args.output_dir, 'fig_qos_radar.png'))

        # Ablation waterfall
        ablation = [r for r in std if r.category == 'ablation']
        if ablation:
            all_abl = std + [r for r in std if r.method == 'TAPDT' and r.category == 'offline_rl']
            plot_ablation_waterfall(all_abl, os.path.join(args.output_dir, 'fig_ablation.png'))

    # Generalization plot
    if len(all_scenario_results) >= 2:
        plot_generalization(all_scenario_results, os.path.join(args.output_dir, 'fig_generalization.png'))

    # ── Generate Report ──
    generate_report(all_scenario_results, args.output_dir)

    # ── Print Terminal Summary ──
    print(f"\n{'='*70}")
    print("  FINAL SUMMARY")
    print(f"{'='*70}")
    for scenario, results in all_scenario_results.items():
        best = max(results, key=lambda x: x.overall_acc)
        print(f"  {scenario}: Best = {best.method} ({best.overall_acc*100:.2f}%)")
    print(f"\n  All outputs saved to: {args.output_dir}/")


if __name__ == '__main__':
    main()
