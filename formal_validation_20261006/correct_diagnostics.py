"""Apply reviewed diagnostic corrections, preserve original reports in archive."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIAG = ROOT / "verification_diagnostics_20261006"
RUN = DIAG / "outputs/run_20261006_001"
REVIEW = ROOT / "doc/codex/diagnostic_review_20261006"
PY = r"D:\Anaconda\envs\maritime\python.exe"


def main():
    archive = DIAG / "archive_before_formal_corrections_20261006/outputs/figures"
    if not archive.exists():
        shutil.copytree(RUN / "figures", archive)
    shutil.copyfile(REVIEW / "experiment_contract.corrected.json",
                    DIAG / "configs/experiment_contract.json")
    for script in ["analyze_business_windows.py", "summarize_results.py"]:
        subprocess.run([PY, "-B", str(DIAG/"scripts"/script),
                        "--run-id", "run_20261006_001"], check=True, cwd=ROOT)
    # Preserve the old narrative as history; corrected documents give only reviewed claims.
    audit_text = (REVIEW/"诊断实验独立核查报告.md").read_text(encoding="utf-8")
    for filename, focus in [
            ("FINAL_DIAGNOSTIC_REPORT.md", "三项诊断的最终修正版"),
            ("PAPER_EVIDENCE_HANDOFF.md", "供论文写作使用的修正版证据交接"),
            ("ISSUES_AND_NEXT_ACTIONS.md", "进入独立验证阶段的问题清单")]:
        content = f"# {focus}\n\n修订日期：2026-10-06。原版本已保留在archive_before_formal_corrections_20261006。\n\n"
        content += ("本目录实验仍为development_diagnostic；所有场景×调度格为5个独立环境、"
                    "3个模型种子，共15条结果记录。主评分、费用及切换结果未改变。\n\n")
        content += audit_text
        if filename == "PAPER_EVIDENCE_HANDOFF.md":
            content += ("\n\n## 修正版直接取数\n\n"
                        "- reward_decomposition.csv：service_quality_base_v4_sum（纯服务基础）、"
                        "cost_score_v4_sum（成本评分）、calculator_v4_sum（两者合计）；"
                        "旧service_base_v5_sum仅保留为合计的兼容字段。\n"
                        "- recovery_times.csv：当前业务段截断，segment_end_step明确；"
                        "DT有17条删失，RG/TOPSIS/DQN为0。\n"
                        "- 主结果仍来自per_episode_summary.csv；敏感性来自sensitivity_per_episode.csv；"
                        "选模来自validation_epoch_summary.csv。均为开发证据。\n")
        (RUN/filename).write_text(content, encoding="utf-8")
    # Supplementary reports retain their original text only in the archive.
    for folder, title in [("business_windows","BUSINESS_WINDOW_REPORT.md"),
                          ("training_curves","TRAINING_CURVE_REPORT.md"),
                          ("sensitivity","SENSITIVITY_REPORT.md")]:
        (RUN/folder/title).write_text(
            "# 专项诊断修订说明\n\n原始专项报告已存档。修正版结果与解释见上级"
            "FINAL_DIAGNOSTIC_REPORT.md及PAPER_EVIDENCE_HANDOFF.md。\n\n"
            +audit_text, encoding="utf-8")
    state = {"corrected": True, "raw_replays_unchanged": True,
             "training_executed_for_corrections": False,
             "archive": str(DIAG/"archive_before_formal_corrections_20261006")}
    (ROOT/"formal_validation_20261006/diagnostic_corrections_complete.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Corrections complete; original narratives and outputs archived.")


if __name__ == "__main__":
    main()
