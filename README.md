# MD-ICDT for maritime multimodal link selection

这是与 Sensors 投稿稿件配套的独立代码副本。正式结果使用论文中的原冻结模型。项目根目录可以是任意本地路径，运行命令时请先进入本目录。

## 内容

| 目录 | 用途 |
| --- | --- |
| `source/maritime_sim_V6` | 海上场景、链路物理环境、业务奖励和 LTE、LEO、GEO、LoRa、VHF 模块 |
| `source/dual_link` | 双链路事件时间仿真、正式评分、A–D 评估、统计汇总和制图 |
| `source/TA_PDT` | MD-ICDT、各对照模型及训练和推理代码，包含最新 D2 偏好批次处理 |
| `training/event_driven` | 基于当前双链路仿真的数据生成和适配训练 |
| `formal_validation_20261006`、`supervision_ablation_20261012`、`rollout_distillation_20261117`、`frozen_artifacts` | 原始训练记录、场景清单、冻结权重、归一化和轻量对照所需输入 |
| `doc/实验结果/双链路切换重评_20261203/results` | 论文评估的归档汇总、逐回合数据和评分权重 |
| `历史版本/20261203整理前` | 现有评估和归档审计读取的正式轨迹、对照物理轨迹和种子清单 |
| `manuscript_figures` | 英文制图源码、绘图数据和计时环境记录 |

正式评估的冻结权重和适配训练生成的试训权重分别保存。试训入口验证数据生成、训练和验证流程。正式论文结果使用 `run_dual_link.py` 所读取的冻结权重。冻结目录中的历史训练入口保留原研究环境及来源记录，本文档以下命令使用当前的双链路工作流。

## Python 环境

本地实测环境为 Windows、Python 3.10.19、PyTorch 2.5.1+cu121 及 RTX 4070 SUPER。可在已有对应环境下直接运行。下列命令可创建新的 CUDA 环境。

从 GitHub 克隆后，运行 `git lfs pull` 取回冻结训练目录中的两个大 CSV。

```powershell
conda create -n mdict-replication python=3.10.19
conda activate mdict-replication
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

CPU 版 PyTorch 对应索引为 `https://download.pytorch.org/whl/cpu`，安装后评估入口使用 `--device cpu`。Windows 下使用 Conda 的 `conda activate` 可使绘图进程找到环境里的 DLL。若使用完整的 Python 路径启动，确保该环境的 `Library/bin` 也在 PATH 中。中文统计图使用 Arial 和 Microsoft YaHei 渲染。

## 冒烟核验

```powershell
python -X utf8 -B source/dual_link/experiments/run_dual_link.py --check-only
python -X utf8 -B source/dual_link/experiments/run_suite.py --group A --phase ablations --smoke
python -X utf8 -B source/dual_link/experiments/run_suite.py --group B --smoke
python -X utf8 -B source/dual_link/experiments/run_suite.py --group C --smoke
python -X utf8 -B source/dual_link/experiments/run_suite.py --group D --smoke
python -X utf8 -B training/event_driven/scripts/run_event_training.py --phase smoke --workers 1
```

A–D 默认写到 `历史版本/实验运行/双链路切换重评_20261203/validation`，短训练写到 `历史版本/实验运行/双链路模型训练`。同一个评估输出目录会保留设备、批次和代码校验信息。需要另开一次评估冒烟时，可用 `run_suite.py --run-root <新目录>`。

## 复核归档结果及重绘图表

```powershell
python -X utf8 -B source/dual_link/experiments/audit_completed.py
python -X utf8 -B source/dual_link/experiments/plot_manuscript.py
```

归档审计核对 6,200 个正式闭环回合与 240 个固定轨迹预算复评。制图脚本使用归档数据重新导出图 5–8 的统计数据及中文版图件。英文制图源码和绘图数据见 `manuscript_figures`。如果有适配的 `@oai/artifact-tool` Node.js 运行环境，可执行 `node manuscript_figures/build_figures.mjs <输出.pptx>`。若模块安装在其他位置，可将 `ARTIFACT_TOOL_MODULE` 指向其入口文件。

正式重跑使用 `python -X utf8 -B source/dual_link/experiments/run_dual_link.py`，其结果可再用 `export_results.py` 导出。正式重跑的耗时和输出量显著大于冒烟。本次执行记录见 `verification/smoke_report.json`。

## 副本中的适配

旧冻结源码清单仍用于检查评估依赖。评估入口另核对了后来更新的两份 D2 训练和测试文件的指定哈希，并核对对应的旧源码副本。评估入口也接受 CPU 参数，制图的面板布局校验位于本地绘图脚本内。结果导出时会随报告复制一份相应的归档审计回执。
