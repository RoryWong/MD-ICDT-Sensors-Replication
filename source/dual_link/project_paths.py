"""Locations for current code, frozen inputs, published results, and reruns."""

from pathlib import Path


CODE = Path(__file__).resolve().parent
WORKSPACE = CODE.parents[1]
HISTORY = WORKSPACE / "历史版本"
SNAPSHOT = HISTORY / "20261203整理前"
VERSION = "双链路切换重评_20261203"
COMPLETED = SNAPSHOT / VERSION
COMPLETED_RUNS = COMPLETED / "runs"
PUBLISHED = WORKSPACE / "doc" / "实验结果" / VERSION
PUBLISHED_RESULTS = PUBLISHED / "results"
RERUN = HISTORY / "实验运行" / VERSION
RERUN_RUNS = RERUN / "runs"
RERUN_RESULTS = RERUN / "results"
STANDALONE_OUTPUT = RERUN / "standalone"
TRAINING_OUTPUT = HISTORY / "实验运行" / "双链路模型训练"
