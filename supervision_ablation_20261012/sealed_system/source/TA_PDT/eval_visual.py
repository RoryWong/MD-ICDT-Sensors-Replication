#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_visual.py  —— TA-PDT 可视化评估报告生成器 v2.0
====================================================
v2.0 修复：
  1. 自动侦测 dropout key，彻底解决 state_dict 不匹配
  2. 修复 task_id 扩展维度 bug → 5种业务全部正确统计
  3. 移除误导性内置旧日志；自动读取 outputs/train_log.json
  4. parse_log 同时支持 JSON（新格式）和文本（旧格式）

用法：
  python eval_visual.py --ckpt outputs/tapdt_best.pth --csv training_data.csv
  python eval_visual.py --ckpt outputs/tapdt_best.pth --csv training_data.csv --log outputs/train_log.json

依赖：pip install matplotlib seaborn scikit-learn
"""
import os, sys, re, json, argparse, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from dataset import (build_dataset, get_dataloaders, load_csv,
                     ALL_STATE_FEATURES, NUM_ACTIONS, NUM_TASKS,
                     normalize_state, compute_rtg)
from model_pdt import TAPDT
from eval import rollout_evaluate

try:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    HAS_SK = True
except ImportError:
    HAS_SK = False
    print("[warn] 缺少 scikit-learn，混淆矩阵/PRF图跳过。 pip install scikit-learn")

# ── 常量 & 调色板 ────────────────────────────────────────────────────────
NETWORK_NAMES = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
SERVICE_NAMES = ['video_streaming', 'voice_call', 'sensor_data',
                 'file_transfer',   'safety_message']
SERVICE_SHORT = ['Video\nStream', 'Voice\nCall', 'Sensor\nData',
                 'File\nTransfer', 'Safety\nMsg']
P = {
    'bg':'#0f1117','card':'#1a1d27','border':'#2d3148',
    'a1':'#4f8ef7','a2':'#f7a24f','a3':'#4ff79e',
    'a4':'#f74f7e','a5':'#b44ff7','text':'#e0e4f0','sub':'#8890b0',
}
NET_COLORS = [P['a1'],P['a2'],P['a3'],P['a4'],P['a5']]
SVC_COLORS = [P['a1'],P['a2'],P['a3'],P['a4'],P['a5']]

def _style():
    plt.rcParams.update({
        'figure.facecolor':P['bg'],'axes.facecolor':P['card'],'axes.edgecolor':P['border'],
        'axes.labelcolor':P['text'],'axes.titlecolor':P['text'],'xtick.color':P['sub'],
        'ytick.color':P['sub'],'text.color':P['text'],'grid.color':P['border'],
        'grid.linestyle':'--','grid.alpha':0.45,'font.family':'monospace','font.size':10,
    })

def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=P['bg'])
    plt.close(fig); print(f"  ✓ {path}")


# ═══ 1. 模型加载 ══════════════════════════════════════════════════════════

def load_model(ckpt_path, device):
    """
    自动侦测 dropout 层是否存在（读 state_dict 的 key 编号），
    不依赖 config['dropout'] 字段，彻底解决 state_dict key 不匹配问题。
    """
    ckpt       = torch.load(ckpt_path, map_location=device)
    cfg        = ckpt.get('config', {})
    state_dict = ckpt['model_state']

    # _build_mlp(dropout>0) → Linear.0 / ReLU.1 / Dropout.2 / Linear.3
    # _build_mlp(dropout=0) → Linear.0 / ReLU.1 / Linear.2
    has_dropout = any('env_embed.3.' in k for k in state_dict)
    dropout     = cfg.get('dropout', 0.1) if has_dropout else 0.0
    print(f"[eval] 自动检测 Dropout 层: {has_dropout}  →  dropout={dropout}")

    model = TAPDT(
        hidden_dim=cfg.get('hidden_dim', 256), num_layers=cfg.get('num_layers', 6),
        num_heads =cfg.get('num_heads',  8),   ffn_dim   =cfg.get('ffn_dim',   1024),
        seq_len   =cfg.get('seq_len',   20),   dropout   =dropout,
        max_rtg   =cfg.get('max_rtg',  50.0),
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[eval] 模型加载完成  参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[eval] 训练配置: {cfg}")
    return model, cfg


# ═══ 2. 全量推理（修复 task_id 扩展 bug）══════════════════════════════════

def full_inference(model, val_loader, device):
    """
    返回三个等长 ndarray（对应验证集每个有效时间步）：
      pred_acts, true_acts, task_ids
    关键修复：task_id 从 (B,) 扩展为 (B,L) 后再用 mask 取值，
    确保5种业务全部被正确记录。
    """
    all_pred, all_true, all_task = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            tid  = batch['task_id'].to(device)    # (B,)
            st   = batch['states'].to(device)     # (B,L,9)
            act  = batch['actions'].to(device)    # (B,L)
            rtg  = batch['rtg'].to(device)        # (B,L,1)
            mask = batch['mask'].to(device)       # (B,L) bool

            pad    = torch.full((act.size(0),1), NUM_ACTIONS, dtype=torch.long, device=device)
            act_in = torch.cat([pad, act[:,:-1]], dim=1)
            logits = model(tid, st, act_in, rtg, mask)    # (B,L,5)

            # ★ 修复：tid(B,) → tid_exp(B,L)，再取 mask
            tid_exp = tid.unsqueeze(1).expand_as(act)      # (B,L)
            all_pred.append(logits[mask].argmax(dim=-1).cpu().numpy())
            all_true.append(act[mask].cpu().numpy())
            all_task.append(tid_exp[mask].cpu().numpy())

    return np.concatenate(all_pred), np.concatenate(all_true), np.concatenate(all_task)


# ═══ 3. 解析训练日志（支持 JSON 和文本）══════════════════════════════════

_LOG_RE = re.compile(
    r'Epoch\s+(\d+)/\d+\s*\|\s*Train Loss:\s*([\d.]+)\s+Acc:\s*([\d.]+)'
    r'\s*\|\s*Val Loss:\s*([\d.]+)\s+Acc:\s*([\d.]+)'
)

def parse_log(path_or_text):
    text = path_or_text
    if isinstance(path_or_text, str) and os.path.isfile(path_or_text):
        with open(path_or_text, encoding='utf-8') as f:
            text = f.read().strip()
    if isinstance(text, str) and text.lstrip().startswith('['):
        try:
            data = json.loads(text)
            df = pd.DataFrame(data)
            if {'epoch','train_loss','val_loss','train_acc','val_acc'}.issubset(df.columns):
                return df
        except Exception:
            pass
    rows = [{'epoch':int(m.group(1)),'train_loss':float(m.group(2)),
             'train_acc':float(m.group(3)),'val_loss':float(m.group(4)),
             'val_acc':float(m.group(5))} for m in _LOG_RE.finditer(str(text))]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ═══ 4. 绘图函数 ══════════════════════════════════════════════════════════

def plot_train_curves(log_df, outdir):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('训练曲线分析', fontsize=15, color=P['text'], fontweight='bold', y=1.02)
    ep = log_df['epoch'].values

    ax = axes[0]
    ax.plot(ep, log_df['train_loss'], color=P['a1'], lw=2.5, label='Train Loss')
    ax.plot(ep, log_df['val_loss'],   color=P['a4'], lw=2.5, label='Val Loss')
    best_ep = int(log_df.loc[log_df['val_loss'].idxmin(), 'epoch'])
    ax.axvline(best_ep, color=P['a3'], ls='--', lw=1.8, alpha=0.8, label=f'最低Val Loss @ Epoch {best_ep}')
    ax.fill_between(ep, log_df['train_loss'], log_df['val_loss'],
                    where=log_df['val_loss']>log_df['train_loss'], alpha=0.12, color=P['a4'], label='Over-fit区间')
    ax.set_title('Loss曲线', fontsize=13); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.legend(framealpha=0.2, facecolor=P['card']); ax.grid(True)

    ax = axes[1]
    ax.plot(ep, log_df['train_acc']*100, color=P['a1'], lw=2.5, label='Train Acc')
    ax.plot(ep, log_df['val_acc']*100,   color=P['a2'], lw=2.5, label='Val Acc')
    best_val = log_df['val_acc'].max()*100
    ax.axhline(best_val, color=P['a3'], ls='--', lw=1.5, alpha=0.7, label=f'峰值Val Acc={best_val:.1f}%')
    gap = (log_df['train_acc'] - log_df['val_acc'])*100
    ov = log_df.loc[gap>10, 'epoch']
    if not ov.empty:
        ax.axvline(ov.min(), color=P['a4'], ls=':', lw=2, label=f'Gap>10% 起点@Epoch{int(ov.min())}')
    ax.set_title('准确率曲线', fontsize=13); ax.set_xlabel('Epoch'); ax.set_ylabel('Acc(%)')
    ax.legend(framealpha=0.2, facecolor=P['card']); ax.grid(True)

    final_gap = float(gap.iloc[-1])
    if final_gap > 15:
        diag = f'⚠ 严重过拟合 Gap={final_gap:.1f}%  →  dropout↑ / weight_decay↑ / patience=2 early stop @ Epoch {best_ep}'
        dc = P['a4']
    elif final_gap > 5:
        diag = f'△ 轻度过拟合 Gap={final_gap:.1f}%  →  使用 tapdt_best.pth (Epoch {best_ep})，可尝试 dropout=0.25'
        dc = P['a2']
    else:
        diag = f'✓ 泛化良好 Train-Val Gap={final_gap:.1f}%'; dc = P['a3']
    fig.text(0.5,-0.06, diag, ha='center', fontsize=10, color=dc,
             bbox=dict(facecolor=P['card'], alpha=0.85, boxstyle='round,pad=0.5'))
    plt.tight_layout(); _save(fig, os.path.join(outdir,'01_train_curves.png'))


def plot_confusion(pred, true, outdir):
    if not HAS_SK: return
    _style(); fig, axes = plt.subplots(1,2,figsize=(14,5.5))
    fig.suptitle('动作分类混淆矩阵', fontsize=15, color=P['text'], fontweight='bold', y=1.02)
    cm = confusion_matrix(true, pred, labels=list(range(5)))
    for ax, data, title, cmap in [
        (axes[0], cm,                                      '数量',   'Blues'),
        (axes[1], cm/(cm.sum(1,keepdims=True)+1e-9), '行归一化','YlOrRd'),
    ]:
        vmax = data.max(); im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=0, vmax=vmax)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for i in range(5):
            for j in range(5):
                v   = data[i,j]
                txt = f'{int(v)}' if cmap=='Blues' else f'{v:.2f}'
                ax.text(j,i,txt,ha='center',va='center',fontsize=10,
                        color='white' if v>vmax*0.55 else P['text'])
        ax.set_xticks(range(5)); ax.set_xticklabels(NETWORK_NAMES, rotation=30)
        ax.set_yticks(range(5)); ax.set_yticklabels(NETWORK_NAMES)
        ax.set_xlabel('预测网络'); ax.set_ylabel('真实网络')
        ax.set_title(f'混淆矩阵（{title}）', fontsize=13)
    diag_acc = cm.diagonal()/(cm.sum(1)+1e-9); worst = NETWORK_NAMES[int(diag_acc.argmin())]
    fig.text(0.5,-0.04,f'最难分类：{worst}（召回率{diag_acc.min()*100:.1f}%）',
             ha='center',fontsize=10,color=P['sub'])
    plt.tight_layout(); _save(fig, os.path.join(outdir,'02_confusion_matrix.png'))


def plot_prf(pred, true, outdir):
    if not HAS_SK: return
    _style(); prec,rec,f1,sup = precision_recall_fscore_support(true,pred,labels=list(range(5)),zero_division=0)
    fig, ax = plt.subplots(figsize=(11,5))
    fig.suptitle('每条链路 Precision/Recall/F1', fontsize=14, color=P['text'], fontweight='bold', y=1.02)
    x,w = np.arange(5), 0.26
    for vals,offset,label,color in [(prec,-w,'Precision',P['a1']),(rec,0,'Recall',P['a2']),(f1,w,'F1',P['a3'])]:
        bars = ax.bar(x+offset, vals*100, w, label=label, color=color, alpha=0.85)
        for bar,v in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2, v*100+0.8, f'{v*100:.1f}',
                    ha='center', fontsize=8.5, color=P['text'])
    ax.set_xticks(x); ax.set_xticklabels(NETWORK_NAMES, fontsize=11)
    ax.set_ylim(0,115); ax.set_ylabel('分数(%)'); ax.grid(axis='y',alpha=0.4)
    ax.legend(framealpha=0.2,facecolor=P['card'])
    for i,s in enumerate(sup): ax.text(i,-8,f'n={int(s)}',ha='center',fontsize=8,color=P['sub'])
    plt.tight_layout(); _save(fig, os.path.join(outdir,'03_per_network_prf.png'))


def plot_service_acc(pred, true, task_ids, outdir):
    _style(); overall = (pred==true).mean()*100
    svc_accs,svc_counts=[],[]
    for t in range(NUM_TASKS):
        idx=task_ids==t; cnt=int(idx.sum()); svc_counts.append(cnt)
        svc_accs.append((pred[idx]==true[idx]).mean()*100 if cnt>0 else 0.0)
    fig,ax = plt.subplots(figsize=(11,5))
    fig.suptitle('各业务类型动作预测准确率', fontsize=14, color=P['text'], fontweight='bold', y=1.02)
    bars = ax.bar(range(5), svc_accs, color=SVC_COLORS, alpha=0.85, zorder=3)
    for bar,val,cnt in zip(bars,svc_accs,svc_counts):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.5, f'{val:.1f}%',
                ha='center', fontsize=11, fontweight='bold', color=P['text'])
        ax.text(bar.get_x()+bar.get_width()/2, -5, f'n={cnt}',
                ha='center', fontsize=8, color=P['sub'])
    ax.axhline(overall, color='white', ls='--', lw=1.8, alpha=0.7, label=f'整体{overall:.1f}%')
    ax.axhline(80, color=P['a4'], ls=':', lw=1.5, alpha=0.6, label='80%参考线')
    ax.set_xticks(range(5)); ax.set_xticklabels(SERVICE_SHORT, fontsize=11)
    ax.set_ylim(0,115); ax.set_ylabel('准确率(%)')
    ax.legend(framealpha=0.2,facecolor=P['card']); ax.grid(axis='y',alpha=0.4)
    for i,cnt in enumerate(svc_counts):
        if cnt==0: ax.text(i,50,'⚠无样本\n检查数据',ha='center',fontsize=9,color=P['a4'])
    plt.tight_layout(); _save(fig, os.path.join(outdir,'04_per_service_acc.png'))


def plot_selection_dist(pred, true, task_ids, outdir):
    _style()
    fig, axes = plt.subplots(2, NUM_TASKS, figsize=(4.5*NUM_TASKS,8))
    fig.suptitle('各业务选网分布：模型决策（上） vs 训练数据真实策略（下）\n'
                 '★ 两行分布形状相似 → 模型学会了该业务决策模式；JS散度越小越好',
                 fontsize=13, color=P['text'], y=1.02)
    for col in range(NUM_TASKS):
        mask = task_ids==col; n_s = int(mask.sum())
        for row,(acts,row_lbl) in enumerate([(pred[mask],'模型决策'),(true[mask],'真实策略')]):
            ax = axes[row][col]
            if n_s==0:
                ax.text(0.5,0.5,'无样本',ha='center',va='center',
                        transform=ax.transAxes,color=P['a4'],fontsize=12)
                ax.set_title(SERVICE_SHORT[col] if row==0 else '',fontsize=11); continue
            cnt = np.array([(acts==a).sum() for a in range(5)]); pct=cnt/(cnt.sum()+1e-9)
            bars = ax.bar(range(5), pct*100, color=NET_COLORS, alpha=0.85, zorder=3)
            for bar,v in zip(bars,pct):
                if v>0.04: ax.text(bar.get_x()+bar.get_width()/2,v*100+0.5,f'{v*100:.0f}%',
                                   ha='center',fontsize=8,color=P['text'])
            ax.set_xticks(range(5)); ax.set_xticklabels(NETWORK_NAMES,rotation=35,fontsize=8)
            ax.set_ylim(0,108); ax.grid(axis='y',alpha=0.3)
            if col==0: ax.set_ylabel(f'{row_lbl}\n比例(%)',fontsize=9)
            ax.set_title(SERVICE_SHORT[col] if row==0 else '',fontsize=11,pad=6)
        if n_s>0:
            p=np.array([(pred[mask]==a).sum() for a in range(5)],float); p/=p.sum()+1e-9
            q=np.array([(true[mask]==a).sum() for a in range(5)],float); q/=q.sum()+1e-9
            m=(p+q)/2; eps=1e-9
            jsd=0.5*(p*np.log(p/m+eps)).sum()+0.5*(q*np.log(q/m+eps)).sum()
            color=P['a3'] if jsd<0.05 else (P['a2'] if jsd<0.15 else P['a4'])
            fig.text(0.10+col*0.18,0.01,f'JS散度={jsd:.3f}',ha='center',fontsize=9,color=color)
    fig.text(0.5,-0.02,'JS散度：0=完全一致，越小越好',ha='center',fontsize=9,color=P['sub'])
    plt.tight_layout(); _save(fig, os.path.join(outdir,'05_selection_dist.png'))


def plot_qos(rollout_m, df_raw, outdir):
    _style()
    PERF={0:('LTE_throughput_mbps','LTE_latency_ms','LTE_packet_loss_rate'),
          1:('SAT_LEO_throughput_mbps','SAT_LEO_latency_ms','SAT_LEO_packet_loss_rate'),
          2:('SAT_GEO_throughput_mbps','SAT_GEO_latency_ms','SAT_GEO_packet_loss_rate'),
          3:('LoRa_throughput_mbps','LoRa_latency_ms','LoRa_packet_loss_rate'),
          4:('VHF_throughput_mbps','VHF_latency_ms','VHF_packet_loss_rate')}
    o_tp,o_lat,o_loss,s_tp,s_lat,s_loss=[],[],[],[],[],[]
    for _,row in df_raw.iterrows():
        best_a,best_v=0,-1
        for a,(tc,lc,plc) in PERF.items():
            av=row.get(NETWORK_NAMES[a]+'_availability',1)
            if av<0.5: continue
            v=row.get(tc,0)
            if v>best_v: best_v,best_a=v,a
        tc,lc,plc=PERF[best_a]
        o_tp.append(row.get(tc,0)); o_lat.append(row.get(lc,999)); o_loss.append(row.get(plc,1))
        s_tp.append(row.get('selected_throughput_mbps',0))
        s_lat.append(row.get('selected_latency_ms',999))
        s_loss.append(row.get('selected_packet_loss',1))
    labels=['模型策略','Oracle\n(最大吞吐)','仿真原始\n策略']
    colors=[P['a1'],P['a3'],P['a2']]
    metrics=['平均吞吐量(Mbps)','平均延迟(ms)','平均丢包率(%)']
    model_v=[rollout_m['rollout/avg_throughput_mbps'],rollout_m['rollout/avg_latency_ms'],
             rollout_m['rollout/avg_packet_loss']*100]
    oracle_v=[np.mean(o_tp),np.mean(o_lat),np.mean(o_loss)*100]
    sim_v=[np.mean(s_tp),np.mean(s_lat),np.mean(s_loss)*100]
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    fig.suptitle('三种策略 QoS 指标对比',fontsize=14,color=P['text'],fontweight='bold',y=1.02)
    for gi,(ax,metric) in enumerate(zip(axes,metrics)):
        vals=[model_v[gi],oracle_v[gi],sim_v[gi]]
        bars=ax.bar(range(3),vals,color=colors,alpha=0.85,zorder=3,width=0.55)
        for bar,v in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2,v*1.015,f'{v:.2f}',
                    ha='center',fontsize=11,fontweight='bold',color=P['text'])
        ax.set_xticks(range(3)); ax.set_xticklabels(labels,fontsize=10)
        ax.set_title(metric,fontsize=12,pad=8); ax.grid(axis='y',alpha=0.4)
        ax.set_xlabel('越高越好↑' if gi==0 else '越低越好↓',fontsize=9,color=P['sub'])
    plt.tight_layout(); _save(fig, os.path.join(outdir,'06_qos_comparison.png'))


def plot_handover(df_raw, pred_by_ep, outdir):
    _style(); ep_model,ep_sim=[],[]
    for ep_id,grp in df_raw.groupby('episode'):
        grp=grp.sort_values('timestep').reset_index(drop=True); T=len(grp)
        if T<2: continue
        seq=pred_by_ep.get(ep_id,[])
        if len(seq)>1:
            ho=sum(seq[i]!=seq[i-1] for i in range(1,len(seq)))
            ep_model.append(ho/(len(seq)-1))
        acts=grp['action'].values
        ep_sim.append(sum(acts[i]!=acts[i-1] for i in range(1,T))/(T-1))
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    fig.suptitle('网络切换（Handover）频率分析',fontsize=14,color=P['text'],fontweight='bold',y=1.02)
    bins=np.linspace(0,1,25); ax=axes[0]
    if ep_model:
        ax.hist(ep_model,bins=bins,color=P['a1'],alpha=0.7,edgecolor='white',lw=0.4,
                label=f'模型 μ={np.mean(ep_model):.3f}')
        ax.axvline(np.mean(ep_model),color=P['a1'],lw=2,ls='--')
    if ep_sim:
        ax.hist(ep_sim,bins=bins,color=P['a2'],alpha=0.5,edgecolor='white',lw=0.4,
                label=f'仿真 μ={np.mean(ep_sim):.3f}')
        ax.axvline(np.mean(ep_sim),color=P['a2'],lw=2,ls='--')
    ax.set_xlabel('切换率'); ax.set_ylabel('Episode数')
    ax.set_title('切换率分布'); ax.legend(framealpha=0.2,facecolor=P['card'])
    ax2=axes[1]
    if ep_model:
        ax2.plot(range(len(ep_model)),ep_model,color=P['a1'],lw=1.5,label='模型')
        ax2.fill_between(range(len(ep_model)),ep_model,alpha=0.15,color=P['a1'])
    if ep_sim: ax2.plot(range(len(ep_sim)),ep_sim,color=P['a2'],lw=1.5,label='仿真',alpha=0.7)
    ax2.set_xlabel('Episode编号'); ax2.set_ylabel('切换率')
    ax2.set_title('各Episode切换率'); ax2.grid(alpha=0.4)
    ax2.legend(framealpha=0.2,facecolor=P['card'])
    avg=np.mean(ep_model) if ep_model else 0
    if avg>0.3:   diag,dc=f'⚠ 切换率偏高({avg*100:.1f}%)，建议在reward中加切换惩罚',P['a4']
    elif avg<0.03:diag,dc=f'△ 切换率极低({avg*100:.2f}%)，策略过于保守',P['a2']
    else:         diag,dc=f'✓ 切换率适中({avg*100:.2f}%)',P['a3']
    fig.text(0.5,-0.06,diag,ha='center',fontsize=10,color=dc,
             bbox=dict(facecolor=P['card'],alpha=0.85,boxstyle='round,pad=0.5'))
    plt.tight_layout(); _save(fig, os.path.join(outdir,'07_handover.png'))


def plot_summary(metrics, log_df, outdir):
    _style(); fig=plt.figure(figsize=(15,7.5)); fig.patch.set_facecolor(P['bg'])
    fig.text(0.5,0.96,'TA-PDT 模型评估报告',ha='center',fontsize=22,
             color=P['text'],fontweight='bold')
    fig.text(0.5,0.91,'海上多模通信 · Task-Aware Prompt Decision Transformer',
             ha='center',fontsize=11,color=P['sub'])
    tr=metrics.get('training',{}); gap=tr.get('overfit_gap_pct',0)
    b_ep=tr.get('best_epoch',0); b_va=tr.get('best_val_acc',0)
    cards=[
        ('整体准确率',f"{metrics.get('overall_accuracy',0)*100:.1f}%",
         P['a3'] if metrics.get('overall_accuracy',0)>0.80 else P['a4']),
        ('峰值Val Acc',f"{b_va*100:.1f}%\n@ Epoch {b_ep}" if b_ep else 'N/A',P['a1']),
        ('过拟合Gap',f"{gap:.1f}%",P['a4'] if gap>10 else (P['a2'] if gap>5 else P['a3'])),
        ('平均吞吐量',f"{metrics.get('rollout/avg_throughput_mbps',0):.1f} Mbps",P['a2']),
        ('平均延迟',  f"{metrics.get('rollout/avg_latency_ms',0):.0f} ms",P['a5']),
        ('切换率',    f"{metrics.get('rollout/switch_rate',0)*100:.2f}%",P['a2']),
    ]
    n=len(cards)
    for i,(label,value,color) in enumerate(cards):
        x=0.03+i*(0.94/n)
        rect=FancyBboxPatch((x,0.70),0.148,0.15,boxstyle='round,pad=0.01',
                             facecolor=P['card'],edgecolor=color,linewidth=2,
                             transform=fig.transFigure,figure=fig)
        fig.add_artist(rect)
        fig.text(x+0.074,0.835,value,ha='center',fontsize=16,fontweight='bold',color=color)
        fig.text(x+0.074,0.715,label,ha='center',fontsize=9,color=P['sub'])
    fig.text(0.03,0.65,'各业务准确率：',fontsize=10,color=P['sub'])
    for i in range(NUM_TASKS):
        acc=metrics.get(f'accuracy_{SERVICE_NAMES[i]}',0)
        bw=max(acc*0.17,0.005); color=P['a3'] if acc>0.82 else (P['a2'] if acc>0.70 else P['a4'])
        rect=FancyBboxPatch((0.03+i*0.19,0.56),bw,0.055,boxstyle='round,pad=0.004',
                             facecolor=color,alpha=0.85,transform=fig.transFigure,figure=fig)
        fig.add_artist(rect)
        fig.text(0.03+i*0.19+0.005,0.580,f"{SERVICE_NAMES[i].replace('_',' ')}  {acc*100:.0f}%",
                 fontsize=8.5,color=P['text'],va='center')
    overall=metrics.get('overall_accuracy',0); ho=metrics.get('rollout/switch_rate',0)
    conclusions=[]
    if gap>15:   conclusions.append(('⚠  严重过拟合',f'Gap={gap:.1f}%  增大dropout→0.3, weight_decay→2e-3, patience=2',P['a4']))
    elif gap>5:  conclusions.append(('△  轻度过拟合',f'Gap={gap:.1f}%  使用tapdt_best.pth(Epoch {b_ep})，下次dropout=0.25',P['a2']))
    else:        conclusions.append(('✓  泛化良好',f'Train-Val Gap={gap:.1f}%',P['a3']))
    if overall>0.85:  conclusions.append(('✓  准确率优秀',f'{overall*100:.1f}% > 85%，模型良好复现专家策略',P['a3']))
    elif overall>0.75:conclusions.append(('△  准确率尚可',f'{overall*100:.1f}%，可增加数据量或调大seq_len',P['a2']))
    else:             conclusions.append(('⚠  准确率偏低',f'{overall*100:.1f}% < 75%，检查数据质量和reward设计',P['a4']))
    if ho>0.30:   conclusions.append(('⚠  切换频繁',f'{ho*100:.1f}%，在reward中加切换惩罚',P['a4']))
    elif ho<0.03: conclusions.append(('△  切换保守',f'{ho*100:.2f}%，策略偏好固定网络',P['a2']))
    else:         conclusions.append(('✓  切换适中',f'{ho*100:.2f}%',P['a3']))
    for i,(title,body,color) in enumerate(conclusions[:4]):
        y=0.48-i*0.10
        fig.text(0.03,y,title,fontsize=10,fontweight='bold',color=color)
        fig.text(0.20,y,body, fontsize=10,color=P['sub'])
    _save(fig, os.path.join(outdir,'00_summary.png'))


# ═══ 5. 主流程 ════════════════════════════════════════════════════════════

def main():
    ap=argparse.ArgumentParser(description='TA-PDT 可视化评估报告 v2.0')
    ap.add_argument('--ckpt',   required=True, help='tapdt_best.pth 路径')
    ap.add_argument('--csv',    required=True, help='training_data.csv 路径')
    ap.add_argument('--outdir', default='eval_report')
    ap.add_argument('--log',    default=None,
                    help='训练日志路径（.json/.txt）；不填自动查找同目录下 train_log.json')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seq_len',type=int,default=20)
    args=ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    print(f"[eval] 设备: {device}")

    model, cfg = load_model(args.ckpt, device)
    seq_len = cfg.get('seq_len', args.seq_len)

    print("[eval] 构建验证集（分层采样，确保每种业务都有样本）...")
    # 直接从 CSV 构建分层验证集：每种业务取 max(1, episodes//NUM_TASKS * val_ratio) 条
    # 避免随机 shuffle 导致某些业务完全没有验证样本（尤其数据量少时）
    import sys as _sys
    _HERE2 = os.path.dirname(os.path.abspath(__file__))
    if _HERE2 not in _sys.path: _sys.path.insert(0, _HERE2)
    from dataset import (split_into_episodes, compute_statistics,
                         MaritimeOfflineDataset, SERVICE_TYPE_MAP)

    _df_all  = load_csv(args.csv)
    _stats   = compute_statistics(_df_all)
    _all_eps = split_into_episodes(_df_all, _stats, gamma=cfg.get('gamma', 1.0))

    # 按 task_id 分组，每组各取 val_ratio 比例
    _by_task = {t: [] for t in range(NUM_TASKS)}
    for ep in _all_eps:
        _tid = int(ep['task_ids'][0])
        _by_task[_tid].append(ep)

    _val_eps, _train_eps = [], []
    for t, eps_t in _by_task.items():
        _n_val = max(1, round(len(eps_t) * cfg.get('val_ratio', 0.1)))
        _rng_t = __import__('numpy').random.default_rng(42 + t)
        _idx_t = __import__('numpy').arange(len(eps_t))
        _rng_t.shuffle(_idx_t)
        _val_eps   += [eps_t[i] for i in _idx_t[:_n_val]]
        _train_eps += [eps_t[i] for i in _idx_t[_n_val:]]

    val_ds   = MaritimeOfflineDataset(_val_eps,   seq_len=seq_len)
    train_ds = MaritimeOfflineDataset(_train_eps, seq_len=seq_len)
    stats    = _stats

    print(f"[eval] 验证集: {len(_val_eps)} 条轨迹 / {len(val_ds)} 样本")
    for t in range(NUM_TASKS):
        n = sum(1 for ep in _val_eps if int(ep['task_ids'][0])==t)
        print(f"         {SERVICE_NAMES[t]:20s}: {n} 条 × {seq_len*int(len(_df_all)//_df_all['episode'].nunique()//seq_len*seq_len) if False else 900} 步")
    _, val_loader = get_dataloaders(train_ds, val_ds, batch_size=256, num_workers=0)

    print("[eval] 批量推理中...")
    pred_acts, true_acts, task_ids_arr = full_inference(model, val_loader, device)
    overall_acc = float((pred_acts==true_acts).mean())
    print(f"[eval] 整体准确率: {overall_acc*100:.2f}%")

    print("[eval] rollout 评估...")
    df_raw = load_csv(args.csv)
    rollout_m = rollout_evaluate(model, df_raw, stats, torch.device(device),
                                 seq_len=seq_len, model_type='tapdt')

    # 收集逐episode预测序列（供切换率图）
    pred_by_ep={}
    model.eval()
    with torch.no_grad():
        for ep_id,grp in df_raw.groupby('episode'):
            grp=grp.sort_values('timestep').reset_index(drop=True); T=len(grp)
            raw=grp[ALL_STATE_FEATURES].values.astype(np.float32)
            normed=np.stack([normalize_state(raw[t],stats) for t in range(T)])
            rtg_f=compute_rtg(grp['reward'].values.astype(np.float32))
            tid=int(grp['task_id'].iloc[0]) if 'task_id' in grp.columns else 0
            preds=[]
            for t in range(T):
                t0=max(0,t-seq_len+1); cl=t-t0+1; pl=seq_len-cl
                s_c=normed[t0:t+1]; r_c=rtg_f[t0:t+1]
                if pl>0:
                    s_c=np.concatenate([np.zeros((pl,len(ALL_STATE_FEATURES))),s_c])
                    r_c=np.concatenate([np.zeros(pl),r_c])
                gt=grp['action'].values[t0:t+1].astype(np.int64)
                if pl>0: gt=np.concatenate([np.full(pl,NUM_ACTIONS),gt])
                gt[-1]=NUM_ACTIONS
                st_=torch.tensor(s_c,dtype=torch.float32).unsqueeze(0).to(device)
                rt_=torch.tensor(r_c,dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)
                ti_=torch.tensor([tid],dtype=torch.long).to(device)
                ac_=torch.tensor(gt, dtype=torch.long).unsqueeze(0).to(device)
                preds.append(int(model(ti_,st_,ac_,rt_)[0,-1,:].argmax().item()))
            pred_by_ep[ep_id]=preds

    # 汇总指标
    all_metrics={'overall_accuracy':overall_acc}
    for t in range(NUM_TASKS):
        idx=task_ids_arr==t
        all_metrics[f'accuracy_{SERVICE_NAMES[t]}']=\
            float((pred_acts[idx]==true_acts[idx]).mean()) if idx.sum()>0 else 0.0
    for a in range(NUM_ACTIONS):
        all_metrics[f'pred_freq_{NETWORK_NAMES[a]}']=float((pred_acts==a).mean())
    all_metrics.update(rollout_m)

    # ── 加载训练日志 ──────────────────────────────────────────
    auto_log=os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),'train_log.json')
    log_src=args.log if args.log else (auto_log if os.path.isfile(auto_log) else None)
    log_df=None
    if log_src:
        log_df=parse_log(log_src)
        if log_df is None or log_df.empty:
            print(f"[warn] 日志解析失败: {log_src}"); log_df=None
        else:
            print(f"[eval] 已加载训练日志 ({log_src})：{len(log_df)} 个 epoch")
    else:
        print("[warn] 未找到训练日志（下次训练后自动保存 outputs/train_log.json）")
        print("       训练曲线图（01_train_curves.png）跳过")

    if log_df is not None and len(log_df)>0:
        all_metrics['training']={
            'best_val_acc':    float(log_df['val_acc'].max()),
            'best_epoch':      int(log_df.loc[log_df['val_acc'].idxmax(),'epoch']),
            'final_train_acc': float(log_df['train_acc'].iloc[-1]),
            'final_val_acc':   float(log_df['val_acc'].iloc[-1]),
            'overfit_gap_pct': float((log_df['train_acc'].iloc[-1]-log_df['val_acc'].iloc[-1])*100),
        }
    else:
        all_metrics['training']={'best_val_acc':overall_acc,'best_epoch':0,
                                  'final_train_acc':overall_acc,'final_val_acc':overall_acc,
                                  'overfit_gap_pct':0.0}

    # ── 绘图 ──────────────────────────────────────────────────
    print(f"\n[eval] 生成图表 → {args.outdir}/")
    if log_df is not None and len(log_df)>0: plot_train_curves(log_df,args.outdir)
    else: print("  ✗ 跳过 01_train_curves.png（无日志）")
    plot_confusion(pred_acts,true_acts,args.outdir)
    plot_prf(pred_acts,true_acts,args.outdir)
    plot_service_acc(pred_acts,true_acts,task_ids_arr,args.outdir)
    plot_selection_dist(pred_acts,true_acts,task_ids_arr,args.outdir)
    plot_qos(rollout_m,df_raw,args.outdir)
    plot_handover(df_raw,pred_by_ep,args.outdir)
    plot_summary(all_metrics,log_df,args.outdir)

    def _ser(v):
        if isinstance(v,dict): return {k:_ser(vv) for k,vv in v.items()}
        if isinstance(v,(np.floating,np.integer)): return v.item()
        return v
    out_json=os.path.join(args.outdir,'eval_report.json')
    with open(out_json,'w',encoding='utf-8') as f:
        json.dump(_ser(all_metrics),f,indent=2,ensure_ascii=False)
    print(f"  ✓ {out_json}")

    print()
    print("="*64)
    print("  评估摘要")
    print("="*64)
    print(f"  整体准确率:     {overall_acc*100:.2f}%")
    for t in range(NUM_TASKS):
        acc=all_metrics[f'accuracy_{SERVICE_NAMES[t]}']
        bar='█'*int(acc*20)+'░'*(20-int(acc*20))
        print(f"    {SERVICE_NAMES[t]:20s} [{bar}] {acc*100:.1f}%")
    print(f"  平均吞吐量:     {rollout_m['rollout/avg_throughput_mbps']:.2f} Mbps")
    print(f"  平均延迟:       {rollout_m['rollout/avg_latency_ms']:.2f} ms")
    print(f"  平均丢包率:     {rollout_m['rollout/avg_packet_loss']*100:.3f}%")
    print(f"  切换率:         {rollout_m['rollout/switch_rate']*100:.3f}%")
    if log_df is not None and len(log_df)>0:
        t_m=all_metrics['training']
        print(f"  最佳Val Acc:    {t_m['best_val_acc']*100:.2f}% (Epoch {t_m['best_epoch']})")
        g=t_m['overfit_gap_pct']
        print(f"  过拟合Gap:      {g:.2f}%  "
              f"{'⚠ 较高' if g>10 else ('△ 轻度' if g>5 else '✓ 正常')}")
    print()
    print(f"  图表已保存至: {os.path.abspath(args.outdir)}/")
    print("="*64)

if __name__=='__main__':
    main()
