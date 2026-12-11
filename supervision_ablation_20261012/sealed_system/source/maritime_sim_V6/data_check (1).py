#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_check.py

用途：对海上多链路数据集做自动化质量检查，输出检查报告（控制台 + JSON/CSV），并把可疑行导出。
依赖：pandas, numpy, scipy
运行示例：python data_check.py
         （默认检查当前目录下的 training_data.csv）
"""

import sys
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

# ===================== 可配置阈值（按需调整） =====================
CONFIG = {
    # 列表 — 必须出现的列
    "required_columns": [
        "episode","time_s","lat","lon",
        "distance_to_shore_m","distance_to_bs_m","sea_douglas","speed_kn","heading_deg",
        "LTE_snr_db","LTE_throughput_mbps","LTE_latency_ms","LTE_packet_loss_rate","LTE_rssi_dbm","LTE_availability",
        "SAT_LEO_snr_db","SAT_LEO_throughput_mbps","SAT_LEO_latency_ms","SAT_LEO_packet_loss_rate","SAT_LEO_rssi_dbm","SAT_LEO_availability",
        "SAT_GEO_snr_db","SAT_GEO_throughput_mbps","SAT_GEO_latency_ms","SAT_GEO_packet_loss_rate","SAT_GEO_rssi_dbm","SAT_GEO_availability",
        "LoRa_snr_db","LoRa_throughput_mbps","LoRa_latency_ms","LoRa_packet_loss_rate","LoRa_rssi_dbm","LoRa_availability",
        "VHF_snr_db","VHF_throughput_mbps","VHF_latency_ms","VHF_packet_loss_rate","VHF_rssi_dbm","VHF_availability",
        "action","reward","selected_throughput_mbps","selected_latency_ms","selected_packet_loss","selected_availability"
    ],

    # 期望的数值范围（合理但保守）
    "ranges": {
        "lat": ( -90, 90 ),
        "lon": ( -180, 180 ),
        "speed_kn": (0, 60),  # 航速（节），可根据需求放宽
        "LTE_latency_ms": (5, 1000),   # 宽上限用于容错
        "SAT_LEO_latency_ms": (5, 1000),
        "SAT_GEO_latency_ms": (200, 800),
        "LoRa_latency_ms": (1, 2000),
        "VHF_latency_ms": (1, 500),
        "packet_loss_rate": (0.0, 1.0),
        "availability": (0.0, 1.0),
        "snr_db": (-50, 60)  # dB 范围，过高/过低需关注
    },

    # 专门的规范检查：根据你之前说明的期望（训练前校验用）
    "expected_latency_windows": {
        "LTE_latency_ms": (5, 30),         # LTE 典型 11-15 ms，放宽容错
        "SAT_GEO_latency_ms": (250, 400),  # GEO 往返+处理 ~309ms
        "SAT_LEO_latency_ms": (10, 60)     # LEO 往返+处理 ~15ms
    },

    # 数据驱动检测：判定"接近常数"时用的方差阈值（相对）
    "near_constant_cv_threshold": 1e-3,   # CV（std/mean）小于此即标记（可微调）

    # 异常值检测：Z-score 超过阈值即视为离群
    "zscore_threshold": 4.0,

    # 时间连续性检查：time_s 的间隔阈值（秒）
    "max_time_step_jump": 600  # e.g., 10 min 异常跳变
}

# ===================== 工具函数 =====================
def safe_div(a, b):
    try:
        return a / b
    except Exception:
        return np.nan

def percentile_stats(series):
    return {
        "count": int(series.count()),
        "mean": float(series.mean()) if series.count()>0 else None,
        "std": float(series.std()) if series.count()>0 else None,
        "min": float(series.min()) if series.count()>0 else None,
        "p1": float(np.percentile(series.dropna(), 1)) if series.count()>0 else None,
        "p5": float(np.percentile(series.dropna(), 5)) if series.count()>0 else None,
        "p25": float(np.percentile(series.dropna(), 25)) if series.count()>0 else None,
        "p50": float(np.percentile(series.dropna(), 50)) if series.count()>0 else None,
        "p75": float(np.percentile(series.dropna(), 75)) if series.count()>0 else None,
        "p95": float(np.percentile(series.dropna(), 95)) if series.count()>0 else None,
        "p99": float(np.percentile(series.dropna(), 99)) if series.count()>0 else None,
        "max": float(series.max()) if series.count()>0 else None
    }

# ===================== 主检查函数 =====================
def check_dataset(df, config):
    report = {}
    suspicious_rows = pd.DataFrame()  # 收集需要人工复核的行（合并标记）
    problems = []

    # 1) 必须列检查
    required = config["required_columns"]
    missing_cols = [c for c in required if c not in df.columns]
    report['missing_columns'] = missing_cols
    if missing_cols:
        problems.append(f"缺失必须列: {missing_cols}")

    # 2) 基础统计（按列）
    cols = list(df.columns)
    col_stats = {}
    for c in cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            col_stats[c] = percentile_stats(s)
        else:
            col_stats[c] = {"dtype": str(s.dtype), "n_unique": int(s.nunique()), "n_missing": int(s.isna().sum())}
    report['column_stats'] = col_stats

    # 3) 缺失与 NaN
    missing_summary = df.isna().sum().to_dict()
    report['missing_summary'] = missing_summary
    if any(v>0 for v in missing_summary.values()):
        problems.append("存在缺失值 (see missing_summary)")

    # 4) 时间连续性与 episode 分段检查
    time_problems = []
    if "episode" in df.columns and "time_s" in df.columns:
        for ep, g in df.groupby("episode"):
            times = g["time_s"].values
            if np.any(np.diff(times) < 0):
                time_problems.append(f"episode {ep} time_s 非单调递增")
            jumps = np.diff(times)
            large_jumps = np.where(jumps > config["max_time_step_jump"])[0]
            if len(large_jumps)>0:
                time_problems.append(f"episode {ep} 存在大时间跳变 at indices {large_jumps.tolist()}")
    report['time_problems'] = time_problems
    if time_problems:
        problems.append("时间序列异常（非单调或间断）")

    # 5) 值域检查（规则化）
    range_flags = []
    r = config["ranges"]
    # packet_loss & availability: check any values <0 or >1
    for net in ["LTE","SAT_LEO","SAT_GEO","LoRa","VHF"]:
        pl_col = f"{net}_packet_loss_rate"
        av_col = f"{net}_availability"
        if pl_col in df.columns:
            bad = df[(df[pl_col] < r["packet_loss_rate"][0]) | (df[pl_col] > r["packet_loss_rate"][1])]
            if not bad.empty:
                range_flags.append(f"{pl_col} 超出 [0,1] (rows: {len(bad)})")
                suspicious_rows = pd.concat([suspicious_rows, bad], axis=0)
        if av_col in df.columns:
            bad = df[(df[av_col] < r["availability"][0]) | (df[av_col] > r["availability"][1])]
            if not bad.empty:
                range_flags.append(f"{av_col} 超出 [0,1] (rows: {len(bad)})")
                suspicious_rows = pd.concat([suspicious_rows, bad], axis=0)

    # lat/lon
    if "lat" in df.columns:
        bad = df[(df["lat"] < r["lat"][0]) | (df["lat"] > r["lat"][1])]
        if not bad.empty:
            range_flags.append(f"lat 超范围 ({r['lat']})")
            suspicious_rows = pd.concat([suspicious_rows, bad], axis=0)
    if "lon" in df.columns:
        bad = df[(df["lon"] < r["lon"][0]) | (df["lon"] > r["lon"][1])]
        if not bad.empty:
            range_flags.append(f"lon 超范围 ({r['lon']})")
            suspicious_rows = pd.concat([suspicious_rows, bad], axis=0)

    # latency range checks for each network (general + spec windows)
    latency_range_flags = []
    for col in df.columns:
        if col.endswith("_latency_ms") and col in df.columns:
            lr = config["ranges"].get(col, None)
            if lr:
                bad = df[(df[col] < lr[0]) | (df[col] > lr[1])]
                if not bad.empty:
                    latency_range_flags.append(f"{col} 有值超出 {lr} (count {len(bad)})")
                    suspicious_rows = pd.concat([suspicious_rows, bad], axis=0)
    # also check against expected_latency_windows (strict)
    for col,WINDOW in config["expected_latency_windows"].items():
        if col in df.columns:
            pct_out = ((df[col] < WINDOW[0]) | (df[col] > WINDOW[1])).mean()
            if pct_out > 0.05:  # 如果超出比例 >5%，提示
                latency_range_flags.append(f"{col} 超出期望窗口 {WINDOW} 的比例 {pct_out:.2%}")
    report['range_flags'] = range_flags + latency_range_flags
    if range_flags or latency_range_flags:
        problems.append("存在超出期望范围的数值（见 range_flags）")

    # 6) 近常数/零方差列检查（CV 与 unique 值）
    near_constant = []
    const_cols = []
    for c in df.select_dtypes(include=[np.number]).columns:
        s = df[c].dropna()
        if s.size == 0:
            continue
        std = s.std()
        mean = s.mean()
        if std == 0:
            const_cols.append(c)
        else:
            cv = abs(std / mean) if mean!=0 else np.nan
            if not math.isnan(cv) and cv < config["near_constant_cv_threshold"]:
                near_constant.append((c, float(cv)))
    report['constant_columns'] = const_cols
    report['near_constant_columns'] = near_constant
    if const_cols:
        problems.append(f"存在完全常数列: {const_cols}")
    if near_constant:
        problems.append(f"存在近常数列: {near_constant[:10]} (部分列已列出)")

    # 7) 离群值（Z-score）检测（每个网络重要指标）
    zflags = {}
    z_thresh = config["zscore_threshold"]
    numeric = df.select_dtypes(include=[np.number])
    for col in numeric.columns:
        arr = df[col].dropna().values
        if arr.size < 30:
            continue
        z = np.abs(stats.zscore(arr, nan_policy='omit'))
        if np.nanmax(z) > z_thresh:
            idx = np.where(z > z_thresh)[0]
            zflags[col] = {"n_outliers": int((z>z_thresh).sum()), "max_z": float(np.nanmax(z))}
            suspicious_rows = pd.concat([suspicious_rows, df.iloc[idx]], axis=0)
    report['zscore_flags'] = zflags
    if zflags:
        problems.append(f"存在 Z-score 离群（见 zscore_flags）")

    # 8) 选取泄露检查：selected_throughput 等是否直接等于被选网络对应列
    leakage_flags = []
    action_map = {0: "LTE", 1: "SAT_LEO", 2: "SAT_GEO", 3: "LoRa", 4: "VHF"}
    if "action" in df.columns and "selected_throughput_mbps" in df.columns:
        n_matches = 0
        for _, row in df.iterrows():
            a = int(row["action"])
            net = action_map.get(a)
            if net is None:
                continue
            tcol = f"{net}_throughput_mbps"
            if tcol in df.columns and np.isclose(row["selected_throughput_mbps"], row[tcol], equal_nan=False):
                n_matches += 1
        leakage_flags.append({"rows_matching_selected_equals_network": n_matches})
        if n_matches > 0:
            leakage_flags.append({"note": "selected_* 与网络列直接相等是 offline RL 的正常设计，训练时从输入特征中排除 selected_* 和 reward 即可"})

    report['leakage_flags'] = leakage_flags
    if leakage_flags and leakage_flags[0].get("rows_matching_selected_equals_network", 0) > 0:
        problems.append("selected_* 与网络字段直接相等（offline RL 正常设计，训练时需从输入特征中排除）")

    # 9) reward 与 selected_* 的相关性（数据驱动）
    reward_corr = {}
    if "reward" in df.columns:
        for col in ["selected_throughput_mbps","selected_latency_ms","selected_packet_loss","selected_availability"]:
            if col in df.columns:
                try:
                    reward_corr[col] = float(df["reward"].corr(df[col]))
                except Exception:
                    reward_corr[col] = None
    report['reward_correlation'] = reward_corr

    # 10) action 分布
    dist = {}
    if "action" in df.columns:
        dist['action_counts'] = df['action'].value_counts(dropna=False).to_dict()
        dist['action_labels'] = action_map
    report['distributions'] = dist

    # 11) 行为型检查（重复行）
    dup_rows = df[df.duplicated(keep=False)]
    if not dup_rows.empty:
        report['duplicate_row_count'] = int(dup_rows.shape[0])
        suspicious_rows = pd.concat([suspicious_rows, dup_rows], axis=0)
        problems.append(f"存在重复整行: {int(dup_rows.shape[0])} 行")

    # 12) 最后把 suspicious_rows 去重并返回
    if not suspicious_rows.empty:
        suspicious_rows = suspicious_rows.drop_duplicates()
        report['n_suspicious_rows'] = int(suspicious_rows.shape[0])
    else:
        report['n_suspicious_rows'] = 0

    report['problems_summary'] = problems
    return report, suspicious_rows

# ===================== CLI 与 输出 =====================
def main(path):
    p = Path(path)
    if not p.exists():
        print(f"File not found: {p}")
        return 2

    print(f"Loading {p} ...")
    df = pd.read_csv(p)
    print(f"Loaded {len(df)} rows, {len(df.columns)} cols.")

    report, suspicious = check_dataset(df, CONFIG)

    # 输出控制台概要
    print("\n=== DATA CHECK SUMMARY ===")
    print(f"Missing columns: {report.get('missing_columns', [])}")
    print(f"Columns count: {len(df.columns)}")
    print(f"Problems detected: {len(report.get('problems_summary', []))}")
    for i,pr in enumerate(report.get('problems_summary', []),1):
        print(f"  {i}. {pr}")
    print(f"Suspicious rows: {report.get('n_suspicious_rows', 0)}")

    # === 关键指标速览 ===
    print("\n=== KEY METRICS QUICK VIEW ===")
    # Latency 范围
    for net, label in [("SAT_GEO", "GEO"), ("SAT_LEO", "LEO"), ("LTE", "LTE"),
                        ("LoRa", "LoRa"), ("VHF", "VHF")]:
        col = f"{net}_latency_ms"
        if col in df.columns:
            print(f"  {label} latency range: {df[col].min():.1f} ~ {df[col].max():.1f} ms")

    # Availability 中断率
    for net, label in [("SAT_GEO", "GEO"), ("SAT_LEO", "LEO"), ("LTE", "LTE"),
                        ("LoRa", "LoRa"), ("VHF", "VHF")]:
        col = f"{net}_availability"
        if col in df.columns:
            down_ratio = (df[col] == 0).mean()
            print(f"  {label} availability down ratio: {down_ratio:.4f} ({down_ratio*100:.2f}%)")

    # PLR 最大值
    plr_cols = [f"{net}_packet_loss_rate" for net in ["LTE","SAT_LEO","SAT_GEO","LoRa","VHF"]
                if f"{net}_packet_loss_rate" in df.columns]
    if plr_cols:
        print("  PLR max values:")
        for col in plr_cols:
            print(f"    {col}: {df[col].max():.6f}")

    # ===================== 物理一致性验证 =====================
    CHANNELS = ["LTE", "SAT_LEO", "SAT_GEO", "LoRa", "VHF"]

    # --- [P1] SNR - RSSI 噪底自洽 ---
    print("\n" + "=" * 70)
    print("[P1] Checking RSSI - SNR Noise Floor Consistency")
    print("=" * 70)

    noise_stats = {}
    for ch in CHANNELS:
        rssi_col = f"{ch}_rssi_dbm"
        snr_col = f"{ch}_snr_db"
        if rssi_col not in df.columns or snr_col not in df.columns:
            continue
        noise = df[rssi_col] - df[snr_col]
        noise_stats[ch] = noise
        print(f"  {ch:10s}: NF mean={noise.mean():.2f} dBm  std={noise.std():.4f} dB  "
              f"[{noise.min():.2f}, {noise.max():.2f}]")

    print("\n  Multi-noise-floor check:")
    for ch, noise in noise_stats.items():
        if noise.std() > 5.0:
            print(f"    ⚠ {ch}: noise floor highly unstable (std={noise.std():.2f} dB)")
        elif noise.std() > 0.5:
            print(f"    ~ {ch}: noise floor has natural variation (std={noise.std():.2f} dB)")
        else:
            print(f"    ✓ {ch}: noise floor stable (std={noise.std():.4f} dB)")

    # --- [P2] Shannon 频谱效率反推 ---
    print("\n" + "=" * 70)
    print("[P2] Checking Spectral Efficiency via Shannon")
    print("=" * 70)

    def spectral_efficiency(snr_db):
        snr_linear = 10 ** (snr_db / 10)
        return np.log2(1 + snr_linear)

    for ch in CHANNELS:
        snr_col = f"{ch}_snr_db"
        if snr_col not in df.columns:
            continue
        se = spectral_efficiency(df[snr_col])
        status = "⚠ unrealistically high" if se.max() > 12 else "✓ OK"
        print(f"  {ch:10s}: mean SE={se.mean():.3f}  max SE={se.max():.3f} bps/Hz  {status}")

    # --- [P3] 吞吐量上限检查 ---
    print("\n" + "=" * 70)
    print("[P3] Checking Throughput Caps")
    print("=" * 70)

    THROUGHPUT_CAPS = {
        "LTE": 300, "SAT_LEO": 220, "SAT_GEO": 1, "LoRa": 1, "VHF": 50
    }
    for ch in CHANNELS:
        thr_col = f"{ch}_throughput_mbps"
        if thr_col not in df.columns:
            continue
        cap = THROUGHPUT_CAPS[ch]
        max_val = df[thr_col].max()
        status = f"⚠ EXCEEDS CAP ({cap} Mbps)" if max_val > cap * 1.05 else "✓ within cap"
        print(f"  {ch:10s}: max={max_val:.4f} Mbps  {status}")

    # --- [P4] Latency 合法性 ---
    print("\n" + "=" * 70)
    print("[P4] Checking Latency Sanity")
    print("=" * 70)

    for ch in CHANNELS:
        lat_col = f"{ch}_latency_ms"
        if lat_col not in df.columns:
            continue
        lat = df[lat_col]
        neg = "⚠ NEGATIVE latency!" if lat.min() < 0 else "✓"
        print(f"  {ch:10s}: min={lat.min():.2f}  mean={lat.mean():.2f}  max={lat.max():.2f} ms  {neg}")

    # --- [P5] Packet Loss 合法性 ---
    print("\n" + "=" * 70)
    print("[P5] Checking Packet Loss Range")
    print("=" * 70)

    for ch in CHANNELS:
        pl_col = f"{ch}_packet_loss_rate"
        if pl_col not in df.columns:
            continue
        pl = df[pl_col]
        status = "⚠ outside [0,1]!" if (pl.max() > 1 or pl.min() < 0) else "✓"
        print(f"  {ch:10s}: min={pl.min():.6f}  max={pl.max():.6f}  {status}")

    # --- [P6] Availability vs Throughput 逻辑一致性 ---
    print("\n" + "=" * 70)
    print("[P6] Checking Availability vs Throughput Consistency")
    print("=" * 70)

    for ch in CHANNELS:
        avail_col = f"{ch}_availability"
        thr_col = f"{ch}_throughput_mbps"
        if avail_col not in df.columns or thr_col not in df.columns:
            continue
        bad_rows = df[(df[avail_col] == 1) & (df[thr_col] <= 0.001)]
        if len(bad_rows) > 0:
            print(f"  ⚠ {ch:10s}: available but zero throughput = {len(bad_rows)} rows")
        else:
            print(f"  ✓ {ch:10s}: availability consistent")

    print("\n" + "=" * 70)
    print("PHYSICAL CONSISTENCY VALIDATION COMPLETE")
    print("=" * 70)

    # 详细报告写出
    out_dir = p.parent / (p.stem + "_data_check_report")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report_summary.json"
    suspicious_path = out_dir / "suspicious_rows.csv"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    if report.get('n_suspicious_rows',0) > 0:
        suspicious.to_csv(suspicious_path, index=False)
        print(f"Detailed report written to: {report_path}")
        print(f"Suspicious rows exported to: {suspicious_path}")
    else:
        print(f"Report written to: {report_path} (no suspicious rows)")

    # 快速建议（自动）
    print("\n=== QUICK RECOMMENDATIONS ===")
    if report['missing_columns']:
        print("- 缺失关键列，先补齐再训练。")
    if any(k for k in report['constant_columns']):
        print(f"- 存在完全常数列（{report['constant_columns']}），确认是否应去除或补充变化。")
    if report['near_constant_columns']:
        print(f"- 存在近常数列（示例 {report['near_constant_columns'][:5]}），建议核对是否故障或参数被固定。")
    if report['leakage_flags'] and report['leakage_flags'][0].get("rows_matching_selected_equals_network", 0) > 0:
        print("- 注意：selected_* 字段与网络字段存在直接相等情形。这是 offline RL 的正常设计，")
        print("  训练时请将 selected_*、reward 仅作为 label/目标，不要放入输入特征。")
    if report['n_suspicious_rows']>0:
        print("- 有若干可疑行已导出，请人工审查 suspicious_rows.csv。")
    print("- 若需物理链路预算一致性检查（SNR vs RSSI vs NF），请运行 test_schema_validation.py。")

    print("\nAll done.")
    return 0

# ===================== 入口 =====================
if __name__ == "__main__":
    # 默认检查当前目录下的 training_data.csv
    default_path = "training_data.csv"
    path = sys.argv[1] if len(sys.argv) > 1 else default_path
    sys.exit(main(path))
