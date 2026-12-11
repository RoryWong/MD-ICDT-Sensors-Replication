"""Create the four replacement figures at the figure width in Draft 11."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import PUBLISHED_RESULTS, RERUN

WIDTH_MM = 138.11
MD = "RG-MD-ICDT"
MAIN = ("TOPSIS", "Vanilla-DQN", "Vanilla-DT", MD)
SHORT = ("TOPSIS", "DQN", "DT", "MD-ICDT")
ABLATIONS = ("RG-no-D2", "RG-no-explicit-intent", "RG-gated")
ABLATION_NAMES = ("去 D2 偏好损失", "去显式意图", "启用风险门")
B_METHODS = ("RG-single-soft", "RG-multi-hard")
B_NAMES = ("300 s 单时域软目标", "多时域硬标签")
SEEDS = (0, 7, 42, 101, 202)
BUSINESSES = {"voice_call": "语音", "sensor_data": "传感", "video_streaming": "视频",
              "file_transfer": "文件", "safety_message": "安全消息"}
ROWS = (("heavy_weather_partial_obs", "fixed"), ("heavy_weather_partial_obs", "dynamic"),
        ("open_sea_variable", "fixed"), ("open_sea_variable", "dynamic"))
ROW_NAMES = ("恶劣天气、部分观测\n固定业务", "恶劣天气、部分观测\n动态业务",
             "开阔海域链路扰动\n固定业务", "开阔海域链路扰动\n动态业务")
NAMES = {5: "图5_主要方法的综合评分服务和费用", 6: "图6_显式意图偏好损失与风险门",
         7: "图7_偏好时域与目标形式", 8: "图8_初始业务场景调度与种子"}
OCHRE, BLUE, SLATE, GREEN = ("#9E7147", "#456E98", "#777C8B", "#367967")
COLORS = dict(zip(MAIN, (OCHRE, BLUE, SLATE, GREEN), strict=True))
INK, MUTED, GRID = "#17232B", "#465861", "#E0E6E9"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_data(data_dir):
    manifest = read_json(data_dir / "provenance.json")
    for relative, expected in manifest["data_sha256"].items():
        if sha(data_dir / relative) != expected:
            raise ValueError(f"Experimental source changed: {relative}")
    return manifest["data_sha256"]


def paired_rows(frame, group, metric, baselines, panel):
    selected = frame.loc[(frame.group == group) & (frame.metric == metric)].set_index("baseline").loc[list(baselines)]
    assert selected.index.is_unique and (selected.environments == 100).all()
    assert selected.interval_level.isin((.95, .975)).all()
    return pd.DataFrame({
        "panel": panel, "group": group, "metric": metric, "method": selected.index,
        "value": selected.md_minus_baseline.to_numpy(), "ci_low": selected.interval_low.to_numpy(),
        "ci_high": selected.interval_high.to_numpy(), "ci_level": selected.interval_level.to_numpy(),
        "statistic": "paired_difference", "n_environments": selected.environments.to_numpy(),
    })


def match(raw, methods, group):
    rows = raw.loc[(raw.group == group) & raw.method.isin(methods)].copy()
    assert rows.env_seed.nunique() == 100
    assert (rows[["env_seed", "stratum"]].drop_duplicates().groupby("stratum").size() == 5).all()
    assert rows.exposure_s.eq(900).all() and not rows.duplicated(["env_seed", "seed", "method"]).any()
    for method in methods:
        samples = rows.loc[rows.method == method]
        assert tuple(sorted(samples.seed.unique())) == ((0,) if method == "TOPSIS" else SEEDS)
        assert (samples.groupby("seed").size() == 100).all()
    return rows


def prepare_data(data_dir, output):
    raw_data = pd.read_csv(data_dir / "per_episode_by_business.csv.gz")
    raw = raw_data.query("condition == 'baseline' and business == 'all'")
    a = match(raw, MAIN, "A")
    b = match(raw, (MD, *B_METHODS), "B")
    assert len(a) == 1600 and len(b) == 1500
    contrasts = pd.read_csv(data_dir / "paired_contrasts.csv").query(
        "condition == 'baseline' and panel == 'weighted_mix' and business == 'all'")
    means = pd.read_csv(data_dir / "means.csv").query(
        "group == 'A' and condition == 'baseline' and panel == 'weighted_mix' and business == 'all'")
    parts = [paired_rows(contrasts, "A", "adjusted_score", MAIN[:3], "a")]
    for panel, metric, factor in (("b", "expense_per_hour", .25), ("b", "qos_satisfaction_pct", 1.),
                                  ("c", "physical_outage_pct", 1.), ("d", "requested_switches", 1.),
                                  ("d", "completed_handovers", 1.)):
        selected = means.loc[means.metric == metric].set_index("method").loc[list(MAIN)]
        named_metric = "expense_per_episode" if metric == "expense_per_hour" else metric
        parts.append(pd.DataFrame({
            "panel": panel, "group": "A", "metric": named_metric, "method": selected.index,
            "value": factor * selected["mean"].to_numpy(),
            "ci_low": factor * selected["descriptive_95_low"].to_numpy() if panel == "b" else np.nan,
            "ci_high": factor * selected["descriptive_95_high"].to_numpy() if panel == "b" else np.nan,
            "ci_level": .95 if panel == "b" else np.nan,
            "statistic": "method_mean", "n_environments": 100,
        }))
    a = a.assign(physical_outage_pct=100*a.outage_s/a.exposure_s,
                 requested_switches=a.requests)
    for panel, metric in (("c", "physical_outage_pct"), ("d", "requested_switches"), ("d", "completed_handovers")):
        seed = a.groupby(["method", "seed"])[metric].mean().rename("value").reset_index()
        point = parts[[part.metric.iat[0] for part in parts].index(metric)].set_index("method").value
        np.testing.assert_allclose(seed.groupby("method").value.mean().reindex(point.index), point, atol=1e-7, rtol=0)
        parts.append(seed.assign(panel=panel, group="A", metric=metric, statistic="seed_mean", n_environments=100))
    tables = {5: pd.concat(parts, ignore_index=True), 6: pd.concat([
        paired_rows(contrasts, "A", metric, ABLATIONS, panel)
        for panel, metric in zip("abc", ("adjusted_score", "qos_satisfaction_pct", "physical_outage_pct"), strict=True)
    ], ignore_index=True)}
    b_diff = paired_rows(contrasts, "B", "adjusted_score", B_METHODS, "a")
    measured = b.pivot(index=["env_seed", "seed"], columns="method", values="adjusted_score")
    seed_values = (measured[list(B_METHODS)].rsub(measured[MD], axis=0).groupby("seed").mean()
                   .stack().rename("value").reset_index())
    np.testing.assert_allclose(seed_values.groupby("method").value.mean().reindex(b_diff.method), b_diff.value,
                               atol=1e-7, rtol=0)
    tables[7] = pd.concat([b_diff, seed_values.assign(panel="b", group="B", metric="adjusted_score",
                                                     statistic="paired_seed_difference", n_environments=100)],
                          ignore_index=True)
    main = a.loc[a.method == MD].merge(a.loc[a.method == "TOPSIS", ["env_seed", "adjusted_score"]],
                                      on="env_seed", suffixes=("", "_topsis"), validate="many_to_one")
    main["value"] = main.adjusted_score - main.adjusted_score_topsis
    sizes = main.groupby(["scenario", "business_schedule", "service_type"]).env_seed.nunique()
    assert len(sizes) == 20 and (sizes == 5).all()
    frames = []
    for panel, grouping, keys in (("a", "initial_business", ["service_type"]), ("b", "seed", ["seed"]),
                                  ("c", "task_stratum", ["scenario", "business_schedule", "service_type"])):
        table = main.groupby(keys, as_index=False).agg(value=("value", "mean"), n_environments=("env_seed", "nunique"))
        frames.append(table.assign(panel=panel, group="A", metric="adjusted_score", comparison="MD-ICDT − TOPSIS",
                                   statistic=grouping))
    cross = pd.read_csv(data_dir / "A_main_subgroups.csv").query(
        "metric == 'adjusted_score' and baseline == 'TOPSIS'").set_index(["grouping", "label"]).md_minus_baseline
    for index, grouping, key in [(0, "initial_business", "service_type"), (1, "seed", "seed")]:
        table = frames[index]
        np.testing.assert_allclose(table.value, cross.loc[grouping].loc[table[key].astype(str)],
                                   atol=1e-7, rtol=0)
    check = frames[2].groupby(["scenario", "business_schedule"]).value.mean()
    np.testing.assert_allclose(check, cross.loc["scenario_schedule"].loc[["/".join(x) for x in check.index]],
                               atol=1e-7, rtol=0)
    tables[8] = pd.concat(frames, ignore_index=True)
    for n, df in tables.items():
        assert not df.value.isna().any()
        df.to_csv(output / f"{NAMES[n]}_绘图数据.csv", encoding="utf-8-sig", index=False, float_format="%.9f")
    return tables


def rc():
    plt.rcParams.update({
        "font.family": ["Arial", "Microsoft YaHei"], "font.size": 7.4, "axes.labelsize": 7.4,
        "axes.titlesize": 8.3, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "legend.fontsize": 6.8,
        "axes.linewidth": .7, "lines.linewidth": 1.0, "axes.unicode_minus": True,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK, "figure.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "pdf.compression": 7, "hatch.linewidth": .65,
    })


def rects(number, height_mm, rows, cols, **layout):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4))
    grid = fig.add_gridspec(rows, cols, **layout)
    axes = ([fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
            if number == 8 else [fig.add_subplot(cell) for cell in grid])
    return fig, axes


def panel(ax, letter, title, grid="x"):
    top = 1.038
    ax.text(0, top, letter, transform=ax.transAxes, ha="left", va="bottom", weight="bold", fontsize=9)
    move = offset_copy(ax.transAxes, fig=ax.figure, x=10.5, units="points")
    ax.text(0, top, title, transform=move, ha="left", va="bottom", fontsize=8.1, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", width=.65, length=2.75, pad=3)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=.55)


def forest(ax, rows, labels, colors, lim, xlabel, annotate=None):
    ax.set_xlim(*lim)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.axvline(0, color="#89949A", linewidth=.75, linestyle=(0, (3, 2)), zorder=1)
    for i, (row, color) in enumerate(zip(rows.itertuples(index=False), colors, strict=True)):
        ax.errorbar(row.value, i, xerr=[[row.value-row.ci_low], [row.ci_high-row.value]],
                    fmt="o", color=color, ms=3.9, linewidth=1.15, capsize=2.1, zorder=3)
        if annotate is not None:
            label = f"{row.value:+.{annotate}f}  [{row.ci_low:.{annotate}f}, {row.ci_high:.{annotate}f}]".replace("-", "−")
            ax.text(.990, i+.235, label, transform=ax.get_yaxis_transform(), ha="right", va="top",
                    fontsize=6.45, color=MUTED)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows)-.42, -.54)
    ax.set_xlabel(xlabel, labelpad=3)


def limits(values, fraction=.12, include_zero=False):
    start, stop = float(min(values)), float(max(values))
    if include_zero:
        start, stop = min(start, 0), max(stop, 0)
    padding = max((stop-start)*fraction, .015)
    return start-padding, stop+padding


def forest_limits(rows):
    return limits([*rows.ci_low, *rows.ci_high], include_zero=True)


def point_rows(data, panel_id, metric, order):
    return data.loc[(data.panel == panel_id) & (data.metric == metric) & (data.statistic != "seed_mean")].set_index(
        "method").loc[list(order)]


def figure5(data):
    fig, axes = rects(5, 97.43, 2, 2, left=.133, right=.980, bottom=.09, top=.926, wspace=.47, hspace=.57)
    a, b, c, d = axes
    panel(a, "a", "综合评分配对差值")
    differences = point_rows(data, "a", "adjusted_score", MAIN[:3])
    forest(a, differences, MAIN[:3], [COLORS[m] for m in MAIN[:3]],
           forest_limits(differences), "MD-ICDT 减对照（分）", annotate=2)
    panel(b, "b", "服务与费用操作点", "both")
    spend = point_rows(data, "b", "expense_per_episode", MAIN)
    qos = point_rows(data, "b", "qos_satisfaction_pct", MAIN)
    offsets = {"TOPSIS": (-3.8, 6.1), MD: (3.6, 6.1), "Vanilla-DQN": (3.5, 9.), "Vanilla-DT": (7.5, -1.)}
    for method, display in zip(MAIN, SHORT, strict=True):
        x, y = (item.loc[method] for item in (spend, qos))
        b.errorbar(x.value, y.value, xerr=[[x.value-x.ci_low], [x.ci_high-x.value]],
                   yerr=[[y.value-y.ci_low], [y.ci_high-y.value]],
                   fmt="o", color=COLORS[method], ms=4.35, capsize=1.8, linewidth=.95)
        dx, dy = offsets[method]
        b.annotate(display, (x.value, y.value), xytext=(dx, dy), textcoords="offset points", fontsize=6.8,
                   color=COLORS[method], ha="right" if method == "TOPSIS" else "left",
                   va="top" if dy < 0 else "bottom")
    b.set(xlabel="费用（单位/回合）", ylabel="业务达标率（%）",
          xlim=limits([*spend.ci_low, *spend.ci_high], .23), ylim=limits([*qos.ci_low, *qos.ci_high], .22))
    b.xaxis.set_major_locator(MaxNLocator(5))
    b.yaxis.set_major_locator(MaxNLocator(5))
    panel(c, "c", "物理断链占时", "y")
    panel(d, "d", "请求切换与完成切换", "y")
    for ax, axis_label in ((c, "回合占时（%）"), (d, "次数/回合")):
        ax.set(xlim=(-.54, 3.54), xticks=np.arange(4), xticklabels=SHORT, ylabel=axis_label)
        ax.tick_params(axis="x", length=0)
    for ax, tag, metric, shift, completed in [
        (c, "c", "physical_outage_pct", 0., False),
        (d, "d", "requested_switches", -.16, False),
        (d, "d", "completed_handovers", .16, True),
    ]:
        bar = point_rows(data, tag, metric, MAIN)
        points = data.query("panel == @tag and metric == @metric and statistic == 'seed_mean'")
        for i, method in enumerate(MAIN):
            color = COLORS[method]
            value = bar.loc[method, "value"]
            occurrences = points.loc[points.method == method].sort_values("seed").value.to_numpy()
            assert len(occurrences) == (1 if method == "TOPSIS" else 5)
            x = i + shift
            ax.bar(x, value, width=.52 if tag == "c" else .279, edgecolor=color, linewidth=.7,
                   color="#FFFFFF" if completed else color, hatch="//" if completed else None,
                   alpha=.80 if not completed else .9, zorder=2)
            jitter = np.linspace(-.11 if tag == "c" else -.084, .11 if tag == "c" else .084, len(occurrences))
            if len(jitter) == 1:
                jitter[:] = 0
            ax.scatter(x+jitter, occurrences, s=9, facecolor="white", edgecolor=color, linewidth=.7, zorder=3)
            if tag == "c":
                ax.text(x, max(value, max(occurrences))+.25, f"{value:.2f}",
                        ha="center", va="bottom", fontsize=6.6)
    for ax, tag in ((c, "c"), (d, "d")):
        ax.set_ylim(0, data.loc[data.panel == tag, "value"].max()*1.22)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    d.legend(handles=[Patch(facecolor=SLATE, label="请求"), Patch(facecolor="white", edgecolor=SLATE,
                     hatch="//", label="完成")], loc="upper right", ncol=2, frameon=False,
             handletextpad=.35, columnspacing=.6, borderaxespad=.28)
    return fig


def figure6(data):
    fig, axes = rects(6, 47.40, 1, 3, left=.167, right=.980, bottom=.238, top=.851, wspace=.22)
    metrics = ("adjusted_score", "qos_satisfaction_pct", "physical_outage_pct")
    titles = ("综合评分差", "业务达标率差", "物理断链占时差")
    for i, (ax, letter, title, metric) in enumerate(zip(axes, "abc", titles, metrics, strict=True)):
        panel(ax, letter, title)
        rows = point_rows(data, letter, metric, ABLATIONS)
        forest(ax, rows, ABLATION_NAMES if i == 0 else ("",) * 3, [BLUE, OCHRE, SLATE], forest_limits(rows),
               "完整模型减对照（分）" if i == 0 else "完整模型减对照（百分点）")
        if i:
            ax.tick_params(axis="y", length=0)
    return fig


def figure7(data):
    fig, (a, b) = rects(7, 53.75, 1, 2, left=.185, right=.981, bottom=.189, top=.866, wspace=.50)
    panel(a, "a", "时域与标签形式的比较")
    differences = point_rows(data, "a", "adjusted_score", B_METHODS)
    forest(a, differences, B_NAMES, (BLUE, OCHRE), forest_limits(differences),
           "多时域软目标减对照（分）", annotate=3)
    panel(b, "b", "五个训练种子的配对差值", "y")
    b.axhline(0, color="#89949A", linewidth=.75, linestyle=(0, (3, 2)))
    for method, label, color, marker in zip(B_METHODS, B_NAMES, (BLUE, OCHRE), ("o", "s"), strict=True):
        rows = data.query("panel == 'b' and method == @method").set_index("seed").loc[list(SEEDS)]
        b.plot(np.arange(len(SEEDS)), rows.value, linestyle="none", marker=marker, color=color, ms=3.85, label=label)
    seed_limits = limits(data.loc[data.panel == "b", "value"], .32, include_zero=True)
    b.set(xlim=(-.27, 4.27), ylim=seed_limits, xticks=np.arange(len(SEEDS)), xticklabels=SEEDS,
          ylabel="评分差（分）", xlabel="配对训练种子")
    b.yaxis.set_major_locator(MaxNLocator(5))
    b.legend(loc="upper left", frameon=False, ncols=1, handletextpad=.24, borderaxespad=.38, labelspacing=.32)
    return fig


def figure8(data):
    fig, (a, b, c) = rects(8, 93.71, 2, 2, left=.190, right=.981, bottom=.085, top=.927,
                          wspace=.41, hspace=.57, height_ratios=[1, 1.04])
    panel(a, "a", "分初始业务的平均评分差")
    panel(b, "b", "按训练种子的总体评分差", "y")
    panel(c, "c", "各场景与调度下的初始业务组评分差", None)
    series = data.query("panel == 'a'").set_index("service_type").loc[list(BUSINESSES)].value
    a.barh(range(5), series, color=[GREEN if x >= 0 else OCHRE for x in series], height=.60)
    a.axvline(0, color="#89949A", linewidth=.70, linestyle=(0, (3, 2)), zorder=1)
    for i, value in enumerate(series):
        a.text(value+.070 if value >= 0 else value-.070, i, f"{value:+.2f}".replace("-", "−"),
               ha="left" if value >= 0 else "right", va="center", fontsize=6.65)
    a.set(yticks=range(5), yticklabels=list(BUSINESSES.values()), ylim=(4.52, -.52),
          xlim=limits(series, .22, include_zero=True),
          xlabel="MD-ICDT − TOPSIS（分）")
    a.xaxis.set_major_locator(MaxNLocator(5))
    seed = data.query("panel == 'b'").set_index("seed").loc[list(SEEDS)].value
    b.bar(np.arange(5), seed, color=[GREEN if x >= 0 else OCHRE for x in seed], width=.57)
    b.axhline(0, color="#89949A", linewidth=.70, zorder=3)
    seed_ylim = limits(seed, include_zero=True)
    b.set(xlim=(-.55, 4.55), ylim=seed_ylim, xticks=np.arange(5), xticklabels=SEEDS,
          xlabel="训练种子", ylabel="MD-ICDT − TOPSIS（分）")
    b.yaxis.set_major_locator(MaxNLocator(5))
    raw = data.query("panel == 'c'").pivot(index=["scenario", "business_schedule"], columns="service_type", values="value")
    matrix = raw.loc[list(ROWS), list(BUSINESSES)].to_numpy()
    assert matrix.shape == (4, 5) and np.isfinite(matrix).all()
    cmap = LinearSegmentedColormap.from_list("availability_diverging", ["#955D42", "#F8F7F4", "#33755F"], N=256)
    extreme = max(float(np.max(np.abs(matrix))), .01)
    norm = TwoSlopeNorm(vmin=-extreme, vcenter=0, vmax=extreme)
    c.pcolormesh(np.arange(6)-.5, np.arange(5)-.5, matrix, cmap=cmap, norm=norm,
                 edgecolors="white", linewidth=.35, shading="flat")
    for (row, col), value in np.ndenumerate(matrix):
        luminance = np.dot(cmap(norm(value))[:3], [.2126, .7152, .0722])
        c.text(col, row, f"{value:+.2f}".replace("-", "−"), ha="center", va="center",
               color="#FFFFFF" if luminance < .53 else INK, fontsize=7.4)
    c.set(ylim=(3.5, -.5), xlim=(-.5, 4.5), xticks=np.arange(5), xticklabels=list(BUSINESSES.values()),
          yticks=np.arange(4), yticklabels=ROW_NAMES)
    c.spines[["left", "bottom"]].set_visible(False)
    c.tick_params(axis="both", length=0, pad=4)
    return fig


def verify_layout(fig, number, report):
    """Check panel labels, bounding boxes and alignment before export."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tolerance = 1.5 * fig.dpi / 72
    panels = []
    for letter, ax in zip("abcd"[:len(fig.axes)], fig.axes, strict=True):
        if not any(label.get_text() == letter for label in ax.texts):
            raise ValueError(f"Figure {number} is missing panel {letter}")
        area = ax.get_window_extent(renderer)
        if min(area.width, area.height) <= 0 or not np.isfinite(area.extents).all():
            raise ValueError(f"Invalid geometry in Figure {number}, panel {letter}")
        panels.append({"label": letter, "bounds_px": area.bounds})

    rows_by_top = []
    for ax in fig.axes:
        area = ax.get_window_extent(renderer)
        for row in rows_by_top:
            if abs(row[0].y1 - area.y1) <= tolerance:
                row.append(area)
                break
        else:
            rows_by_top.append([area])
    for row in rows_by_top:
        boxes = sorted(row, key=lambda box: box.x0)
        if np.ptp([box.width for box in boxes]) > tolerance:
            raise ValueError(f"Unequal panel widths in Figure {number}")
        if any(left.x1 > right.x0 + tolerance for left, right in zip(boxes, boxes[1:])):
            raise ValueError(f"Overlapping panels in Figure {number}")

    report.write_text(json.dumps({"passed": True, "panels": panels}, indent=2) + "\n", encoding="utf-8")


def export(fig, number, output, qa):
    verify_layout(fig, number, qa / f"fig{number}_alignment.json")
    stem = output / NAMES[number]
    fig.savefig(stem.with_suffix(".pdf"), format="pdf", metadata={"Title": stem.name, "CreationDate": None})
    fig.savefig(stem.with_suffix(".svg"), format="svg", metadata={"Date": None})
    fig.savefig(stem.with_suffix(".png"), format="png", dpi=600)
    with Image.open(stem.with_suffix(".png")) as image:
        image.convert("RGB").save(stem.with_suffix(".tiff"), compression="tiff_lzw", dpi=(600, 600))
        image.thumbnail((1400, 1100), Image.Resampling.LANCZOS)
        image.save(qa / f"new-{number}.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PUBLISHED_RESULTS / "data")
    parser.add_argument("--output", type=Path, default=RERUN / "11稿替换图与数据")
    args = parser.parse_args()
    manifest = verify_data(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    qa = args.output.parent / "figure_qa"
    qa.mkdir(parents=True, exist_ok=True)
    tables = prepare_data(args.data, args.output)
    rc()
    for number, builder in zip((5, 6, 7, 8), (figure5, figure6, figure7, figure8), strict=True):
        export(builder(tables[number]), number, args.output, qa)
    provenance = {
        "manuscript": "11_Sensors_送审前初稿_表述复检修订_20261129.docx",
        "figure_width_mm": WIDTH_MM,
        "scoring": read_json(args.data / "scoring.json"),
        "raw_source": Path(os.path.relpath(args.data, args.output)).as_posix(),
        "source_data_sha256": manifest,
        "plot_data_checks": {
            "A_main_episodes": 1600, "B_episodes": 1500, "A_strata": 20,
            "A_environments_per_stratum": 5, "case_duration_s": 900,
            "B_seed_means_match_overall": True, "A_subgroup_means_match_overall": True,
        },
        "figure_assets_sha256": {f.name: sha(f) for f in sorted(args.output.glob("图[5678]_*.*"))},
    }
    (args.output / "制图数据来源与校验.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")


if __name__ == "__main__":
    main()
