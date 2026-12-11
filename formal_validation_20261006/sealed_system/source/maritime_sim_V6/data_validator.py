#!/usr/bin/env python3
"""
data_validator.py

Usage:
  python data_validator.py --input training_data.csv --outdir data_check_report

Produces:
  data_check_report/report.json
  data_check_report/report.txt
  data_check_report/*.png (if matplotlib available)

Requirements (install if missing):
  pip install pandas numpy scipy scikit-learn matplotlib seaborn openpyxl
"""
import os, sys, json, argparse, math
from collections import Counter, defaultdict
import pandas as pd
import numpy as np

# plotting
_have_mpl = True
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set(style="whitegrid")
except Exception:
    _have_mpl = False

# sklearn for light classifiers
_have_sklearn = True
try:
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
except Exception:
    _have_sklearn = False

# scipy for z-score
_have_scipy = True
try:
    from scipy import stats
except Exception:
    _have_scipy = False

def human(n):
    for unit in ['','K','M','B']:
        if abs(n) < 1000:
            return f"{n:.0f}{unit}"
        n /= 1000.0
    return f"{n:.1f}T"

def infer_filetype(path):
    lower = path.lower()
    if lower.endswith(".csv"): return "csv"
    if lower.endswith(".xlsx") or lower.endswith(".xls"): return "excel"
    return "csv"

def infer_network_prefixes(cols):
    # heuristics: prefixes before '_' in throughput/latency/sn
    prefixes = set()
    keywords = ['throughput','latency','snr','rssi','packet_loss','availability','avail','bandwidth']
    for c in cols:
        cl = c.lower()
        if any(k in cl for k in keywords) and '_' in c:
            prefixes.add(c.split('_')[0])
    return sorted(prefixes)

def find_cols_by_suffix(cols, suffixes):
    res = []
    for c in cols:
        cl = c.lower()
        for suf in suffixes:
            if suf in cl:
                res.append(c)
                break
    return res

def safe_read(input_path, nrows=None):
    ftype = infer_filetype(input_path)
    if ftype == "excel":
        df = pd.read_excel(input_path, nrows=nrows)
    else:
        df = pd.read_csv(input_path, nrows=nrows, low_memory=False)
    return df

def compute_rtg_series(rewards, gamma=0.99):
    # rewards: 1d numpy
    rtg = np.zeros_like(rewards, dtype=float)
    g = 0.0
    for i in range(len(rewards)-1, -1, -1):
        g = rewards[i] + gamma * g
        rtg[i] = g
    return rtg

def analyze(args):
    inpath = args.input
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    report = {"input": inpath, "rows": None, "cols": None, "checks": {}, "notes": []}
    print("Reading data (this may take a few seconds)...")
    try:
        df = pd.read_csv(inpath, low_memory=False)
    except Exception:
        df = pd.read_excel(inpath)
    nrows, ncols = df.shape
    report['rows'] = int(nrows); report['cols'] = int(ncols)
    cols = df.columns.tolist()
    report['columns'] = cols

    # basic checks
    report['missing_frac_per_col'] = {c: float(df[c].isna().mean()) for c in cols}
    report['duplicate_rows'] = int(df.duplicated().sum())

    # episode / timestep
    ep_col = next((c for c in cols if c.lower() in ('episode','episode_id','traj','traj_id','trajectory')), None)
    ts_col = next((c for c in cols if c.lower() in ('timestep','time','timestamp','step')), None)
    report['episode_col'] = ep_col
    report['time_col'] = ts_col
    if ep_col:
        ep_counts = df[ep_col].value_counts().to_dict()
        report['num_episodes'] = int(len(ep_counts))
        lens = list(ep_counts.values())
        report['episode_length_stats'] = {
            'min': int(min(lens)), 'median': int(np.median(lens)), 'max': int(max(lens)), 'mean': float(np.mean(lens))
        }
        report['episode_lengths'] = {str(k):int(v) for k,v in ep_counts.items()}
    else:
        report['num_episodes'] = 0

    # action / selected_network
    sel_cols = [c for c in cols if c.lower().startswith('selected') or c.lower().startswith('chosen')]
    report['selected_columns'] = sel_cols
    action_col = next((c for c in cols if c.lower() in ('action','action_id','selected_network','selected_net','chosen_network')), None)
    report['action_col'] = action_col

    # detect service column
    svc_col = next((c for c in cols if c.lower() in ('service_type','service','svc')), None)
    report['service_col'] = svc_col
    if svc_col:
        svc_counts = df[svc_col].astype(str).value_counts().to_dict()
        report['service_counts'] = svc_counts
    else:
        report['service_counts'] = {}

    # network prefixes and throughput/latency columns
    prefixes = infer_network_prefixes(cols)
    thr_cols = find_cols_by_suffix(cols, ['throughput','bandwidth'])
    lat_cols = find_cols_by_suffix(cols, ['latency','delay','rtt'])
    snr_cols = find_cols_by_suffix(cols, ['snr','rssi'])
    report['prefixes_detected'] = prefixes
    report['throughput_cols_detected'] = thr_cols
    report['latency_cols_detected'] = lat_cols
    report['snr_cols_detected'] = snr_cols

    # Action distribution
    if action_col and action_col in df.columns:
        ac = df[action_col].astype(str).value_counts()
        total_ac = int(ac.sum())
        ad = {k: float(v/total_ac) for k,v in ac.items()}
        report['action_distribution'] = ad
        report['max_action_frac'] = float(ac.max() / total_ac)
    else:
        report['action_distribution'] = {}
        report['max_action_frac'] = None

    # Outliers detection (zscore if scipy available, also IQR)
    outlier_summary = {}
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    for c in num_cols:
        arr = pd.to_numeric(df[c], errors='coerce').dropna().values
        if arr.size < 20:
            continue
        # IQR outliers
        q1,q3 = np.percentile(arr, [25,75])
        iqr = q3 - q1
        low = q1 - 3*iqr
        high = q3 + 3*iqr
        iqr_count = int(((arr < low) | (arr > high)).sum())
        z_count = None
        if _have_scipy:
            z = np.abs(stats.zscore(arr, nan_policy='omit'))
            z_count = int((z>6).sum())
        if iqr_count>0 or (z_count and z_count>0):
            outlier_summary[c] = {'iqr_outliers': iqr_count, 'z_outliers': z_count}
    report['outlier_columns'] = outlier_summary

    # RTG presence
    rtg_col = next((c for c in cols if 'rtg' in c.lower() or 'return' in c.lower()), None)
    report['rtg_col'] = rtg_col

    # If service_col exists, per-service stats
    per_service = {}
    if svc_col:
        for svc, group in df.groupby(svc_col):
            svc = str(svc)
            sdict = {'count': int(group.shape[0])}
            # per-network throughput/latency means
            per_thr = {}
            per_lat = {}
            for c in thr_cols:
                try:
                    arr = pd.to_numeric(group[c], errors='coerce').dropna()
                    if len(arr)>0:
                        per_thr[c] = {'mean': float(arr.mean()), 'median': float(arr.median()), 'std': float(arr.std()), 'count': int(len(arr))}
                except Exception:
                    pass
            for c in lat_cols:
                try:
                    arr = pd.to_numeric(group[c], errors='coerce').dropna()
                    if len(arr)>0:
                        per_lat[c] = {'mean_ms': float(arr.mean()), 'median_ms': float(arr.median()), 'std_ms': float(arr.std()), 'count': int(len(arr))}
                except Exception:
                    pass
            sdict['throughput'] = per_thr
            sdict['latency'] = per_lat
            # selected / action distribution per service
            if action_col in group.columns:
                ac = group[action_col].astype(str).value_counts(normalize=True).to_dict()
                sdict['selected_frac'] = ac
            else:
                sdict['selected_frac'] = {}
            # selected_is_best_by_thr_frac: check how often selected network had highest throughput among known candidates
            sel_best_cnt = 0
            sel_best_total = 0
            if sel_cols or action_col:
                for idx,row in group.iterrows():
                    # find best prefix by throughput for that row
                    best_pref = None
                    best_val = -1e12
                    for c in thr_cols:
                        val = pd.to_numeric(row.get(c, np.nan), errors='coerce')
                        if not np.isnan(val) and val > best_val:
                            best_val = val
                            best_pref = c.split('_')[0]
                    sel = None
                    # try selected_network col
                    for sc in sel_cols:
                        if sc in row.index and pd.notna(row[sc]):
                            sel = str(row[sc])
                            break
                    # fallback to action numeric -> map by index (not always meaningful)
                    if sel and best_pref:
                        sel_best_total += 1
                        if str(sel).lower().startswith(best_pref.lower()):
                            sel_best_cnt += 1
            sdict['selected_best_frac'] = float(sel_best_cnt/sel_best_total) if sel_best_total>0 else None
            sdict['selected_best_total'] = int(sel_best_total)
            per_service[svc] = sdict
    report['per_service'] = per_service

    # service-only -> action accuracy (predict action by service only)
    soc_acc = None
    if _have_sklearn and svc_col and action_col:
        try:
            tmp = df[[svc_col, action_col]].dropna()
            le = LabelEncoder()
            X = le.fit_transform(tmp[svc_col].astype(str)).reshape(-1,1)
            y = tmp[action_col].astype(str).values
            Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42)
            clf = LogisticRegression(max_iter=400).fit(Xtr,ytr)
            soc_acc = float(clf.score(Xte,yte))
            report['service_only_action_acc'] = soc_acc
        except Exception as e:
            report['service_only_action_acc_error'] = str(e)

    # leakage test: does adding selected_* columns drastically improve predictability?
    leakage = {}
    if _have_sklearn and action_col:
        try:
            sample = df.sample(min(20000, nrows), random_state=0).dropna(subset=[action_col])
            # feature set A: exclude selected_* cols
            featuresA = [c for c in cols if c not in sel_cols + [action_col, ep_col, ts_col] and pd.api.types.is_object_dtype(df[c])==False]
            # If too many numeric features due to states, limit to a subset to avoid explosion
            if len(featuresA) > 50:
                featuresA = featuresA[:50]
            Xb = sample[featuresA].fillna(0)
            # featuresB: include selected_
            featuresB = featuresA + [c for c in sel_cols if c in sample.columns]
            Xs = sample[featuresB].fillna(0)
            y = sample[action_col].astype(str).values
            n = int(0.7*len(sample))
            rf = RandomForestClassifier(n_estimators=50, n_jobs=4, random_state=0)
            rf.fit(Xb.iloc[:n], y[:n])
            acc_b = rf.score(Xb.iloc[n:], y[n:])
            rf2 = RandomForestClassifier(n_estimators=50, n_jobs=4, random_state=0)
            rf2.fit(Xs.iloc[:n], y[:n])
            acc_s = rf2.score(Xs.iloc[n:], y[n:])
            leakage = {'acc_without_selected': float(acc_b), 'acc_with_selected': float(acc_s), 'delta': float(acc_s-acc_b)}
            report['leakage_test'] = leakage
        except Exception as e:
            report['leakage_test_error'] = str(e)

    # reward vs throughput correlations
    corr = {}
    if 'reward' in df.columns:
        for c in thr_cols + lat_cols:
            try:
                sub = df[[c,'reward']].dropna()
                if len(sub) > 10:
                    corr[c] = float(sub.corr().iloc[0,1])
            except Exception:
                pass
        # selected_throughput correlation
        sel_thr_col = next((c for c in cols if c.lower().startswith('selected') and 'throughput' in c.lower()), None)
        if sel_thr_col:
            try:
                corr_sel = df[[sel_thr_col,'reward']].dropna().corr().iloc[0,1]
                report['selected_throughput_reward_corr'] = float(corr_sel)
            except Exception:
                pass
    report['throughput_reward_corr'] = corr

    # Checks & warnings
    checks = {}
    # episodes
    checks['episode_count_ok'] = True
    if report['num_episodes'] < args.min_episodes:
        checks['episode_count_ok'] = False
        checks['episode_count_msg'] = f"episode count {report['num_episodes']} < min {args.min_episodes}"
    # action imbalance
    checks['action_imbalance'] = False
    if report['max_action_frac'] and report['max_action_frac'] > args.action_imbalance_thresh:
        checks['action_imbalance'] = True
        checks['action_imbalance_msg'] = f"max action fraction {report['max_action_frac']:.3f} > {args.action_imbalance_thresh}"
    # leakage
    checks['leakage'] = None
    if 'leakage_test' in report:
        delta = report['leakage_test'].get('delta', 0.0)
        checks['leakage'] = float(delta)
        if delta > args.leakage_delta_thresh:
            checks['leakage_msg'] = f"selected_* increases predictability by delta={delta:.3f} (> {args.leakage_delta_thresh}) -> possible label leakage"
    # service-only mapping strength
    checks['service_only_action_acc'] = report.get('service_only_action_acc')
    if checks['service_only_action_acc'] is not None:
        max_frac = report.get('max_action_frac', 0.0)
        if checks['service_only_action_acc'] > max_frac + args.service_mapping_delta:
            checks['service_mapping_strong'] = True
            checks['service_mapping_msg'] = f"service-only acc {checks['service_only_action_acc']:.3f} > max_action_frac+{args.service_mapping_delta:.3f}"
    # selected best by throughput for video check if video exists
    video_check = None
    if svc_col and 'video' in (k.lower() for k in report['service_counts'].keys()):
        key = next(k for k in report['service_counts'].keys() if k.lower()=='video' or 'video' in k.lower())
        v = report['per_service'].get(key, {})
        val = v.get('selected_best_frac')
        report['video_selected_best_frac'] = val
        if val is not None and val < args.video_selected_best_thresh:
            checks['video_selected_best_warn'] = f"video selected-best-by-throughput fraction {val:.3f} < {args.video_selected_best_thresh}"
    # outliers existence
    checks['num_outlier_cols'] = len(report['outlier_columns'])
    report['checks'] = checks

    # plots
    if _have_mpl:
        try:
            # action distribution plot
            if report['action_distribution']:
                plt.figure(figsize=(6,3))
                keys = list(report['action_distribution'].keys())
                vals = [report['action_distribution'][k] for k in keys]
                plt.bar(range(len(keys)), vals)
                plt.xticks(range(len(keys)), keys, rotation=45)
                plt.title("Action distribution")
                plt.tight_layout(); plt.savefig(os.path.join(outdir,"action_distribution.png")); plt.close()
            # per-service throughput boxplots
            if svc_col:
                for svc, sstat in report['per_service'].items():
                    thr_names = list(sstat['throughput'].keys())
                    if not thr_names: continue
                    data = []
                    labels = []
                    for c in thr_names:
                        colvals = pd.to_numeric(df[df[svc_col].astype(str)==svc][c], errors='coerce').dropna()
                        if len(colvals)>0:
                            data.append(colvals)
                            labels.append(c.split('_')[0])
                    if not data: continue
                    plt.figure(figsize=(8,4))
                    plt.boxplot(data, labels=labels, showfliers=False)
                    plt.title(f"{svc} throughput per network")
                    plt.ylabel("throughput (units in source)")
                    plt.tight_layout(); plt.savefig(os.path.join(outdir,f"throughput_box_{svc}.png")); plt.close()
                    # selected distribution
                    if action_col in df.columns:
                        plt.figure(figsize=(6,3))
                        df[df[svc_col].astype(str)==svc][action_col].astype(str).value_counts(normalize=True).plot.bar()
                        plt.title(f"{svc} selected distribution"); plt.tight_layout(); plt.savefig(os.path.join(outdir,f"selected_dist_{svc}.png")); plt.close()
        except Exception as e:
            print("Plotting failed:", e)

    # write reports
    with open(os.path.join(outdir,"report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(outdir,"report.txt"), "w", encoding="utf-8") as f:
        f.write("Data Validator Report\n")
        f.write("="*60 + "\n")
        f.write(f"Input: {inpath}\nRows: {nrows} Cols: {ncols}\n\n")
        f.write("Key checks summary:\n")
        for k,v in checks.items():
            f.write(f" - {k}: {v}\n")
        f.write("\nNotes:\n")
        for note in report.get('notes', []):
            f.write(" - "+note+"\n")
    print("Report saved to", outdir)
    return report

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', '-i', required=True, help='path to CSV/XLSX training data')
    ap.add_argument('--outdir', '-o', default='data_check_report', help='output folder')
    ap.add_argument('--min_episodes', type=int, default=50, help='min recommended episodes')
    ap.add_argument('--action_imbalance_thresh', type=float, default=0.85, help='max action fraction threshold')
    ap.add_argument('--leakage_delta_thresh', type=float, default=0.05, help='selected_* leakage delta threshold')
    ap.add_argument('--service_mapping_delta', type=float, default=0.10, help='service-only acc > max_action_frac + this = strong mapping')
    ap.add_argument('--video_selected_best_thresh', type=float, default=0.60, help='threshold for video to pick best-by-throughput')
    return ap.parse_args()

if __name__ == '__main__':
    args = parse_args()
    analyze(args)