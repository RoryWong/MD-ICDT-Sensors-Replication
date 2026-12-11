# 已授权的五种子、机制消融与独立验证

任务开始：2026-10-06，当前已跨至2026-10-07。用户已明确授权六步执行，无需再次询问是否开展训练/独立评估。

## 已完成准备

- 原诊断脚本、配置、报告和分析CSV已存档，随后修正服务/成本分解、恢复段截断、删失、独立环境数和合同JSON。
- protocol.json、200个新环境家族的manifest与freeze_hashes.json已在观察新环境之前冻结。
- 原service_v3_8的源码、launcher/runtime/protocol/manifest字节一致复制为sealed_system；训练一律经原guarded launcher，不使用根目录v3.10只读shim训练。
- 204项原run资产（约521MB）已逐项核验hash并只读复制到reference_v38；原C盘run和本项目frozen/source/outputs不改。
- 六项D2基础检查及重复生成、prefix、候选置换、pure/gated强制高低风险区分已实际通过。

## 运行

- run_training.py：串行GPU；补101/202的Critic、Actor、D2、无D2控制及DQN/DT；重新训练五种子的无显式意图臂。原0/7/42的C与B选择结果复用。
- finish_pipeline.py：等训练完成与软件验收通过后，再执行独立评估、预声明统计和图表。提前不打开新环境结果。
- evaluate_independent.py：主比较四方法；无D2、无显式意图和gated三项消融。200环境，五模型种子，TOPSIS只运行一次，共6200条闭环回合。
- summarize_independent.py：主要端点为对TOPSIS的物理断链比例差及v4评分差；各用97.5%交叉bootstrap区间。其他比较95%描述，不能自动宣称全面优势。

进度见progress.json；逐任务日志在logs/，训练命令与退出码在command_ledger.jsonl。训练完成后是training_complete.json，独立流水线完成后是pipeline_complete.json。完成计算不等于已经完成论文结果审读。

## 固定条件

模型结构、v3训练/v4评分、原带门v3验证选模、关门主部署、0/7/42/101/202种子均固定。无D2移除偏好权重而保留等训练更新的B控制；无意图重新训练且所有神经模型/回退显式意图输入归零，历史奖励仍允许间接传达需求。

名义候选延时与实际环境延时差异保留并披露，本次不修改模型或声称延时适应保证。gated作为单列消融，不把风险门触发当安全证明。

预算纠正：共同日志唯一转移45,000；DQN每种子5遍共225,000实际在线训练交互；RG的bootstrap与D2分支另计。没有等总预算主张。

## 持续工作状态

已启动训练和等待后续的流水线。若恢复本聊天，先读progress、日志及marker，不重复启动同一训练。失败任务看command_ledger和日志；不能用缺失模型冒充五种子，也不能跳过门槛先报告独立结果。

最终还需由Codex审读独立数据、验证图表、形成结果/讨论/摘要并更新论文；不能在任务未完成时宣称六步全部完成。


## 2026-10-07 用户授权的100环境阶段性修订

当前实际评估采用stage100_environment_manifest.json：原200环境中每个分层固定选replica 0..4，共100环境、3100回合。选择发生在任何独立结果被观察之前。原protocol.json、200环境manifest和freeze_hashes.json保持原样；修订原因及解释边界见stage100_amendment.json，修订文件另有stage100_freeze_hashes.json。旧评估脚本保存在archive_before_stage100_20261007。

训练、五模型种子、主方法、消融、指标和选模方式不变。统计和图表动态读取阶段数量。100环境只是初步评估，不能预先保证精度；后续依据结果决定是否追加，不自动运行剩余100环境。若调整模型，则本轮数据成为开发证据，后续需重新冻结评估计划。


## 2026-10-11 最终证据核查与写作主张

步骤1、2完成。evidence_audit_20261011/包含全部回合/trace重算、42比较区间核对、B/C训练与选点溯源、10个已有回合精确重放及审读后的三图。论文主张固定在doc/codex/paper_claims_20261011/。训练、模型、原统计及原图未改；未评估剩余100环境。术语统一为模拟辅助离线训练，去D2臂准确称去D2偏好损失。
