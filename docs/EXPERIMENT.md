# 实验协议

正式实验只接受未开启 `--mock-perception` 的运行。固定 24 个种子，每个种子轮换三类
指令：最值属性、左右关系和最近关系。当前默认配置每个 episode 最多五次总尝试，
其中感知或规划失败可能发生在抓取动作前；以实际配置和 `result.attempts` 为准。

记录以下指标：

- VLM 目标框是否命中真值实例（仅 episode 后评分）。
- SAM 掩码与 MuJoCo segmentation render 真值的 IoU。
- 是否产生有效 GraspNet 候选及候选数量。
- 抓取抬升成功、正确入篮和最终端到端成功。
- 各阶段耗时、VLM 调用次数、重试原因。

目标验收线是 24 个种子端到端正确入篮率不低于 80%。任何 mock 运行、人工点击或读取物体
真值参与决策的运行均不得计入该指标。失败必须生成 `result.json` 和 `events.jsonl`。

批处理为每个子进程隔离 `runtime.run_root`，只读取本次唯一结果并核对身份和退出码。
初始化失败可能尚未生成结果，此时汇总记 `NO_RESULT`；损坏或错配结果记 `DATA_ERROR`。
全部计划运行都保留在分母中。`successes` 只计有效且明确非 mock 的 `DONE`，缺少模式标记
不计正式成功。每批证据保存在汇总文件同级的 `batches/<batch_id>/`。

当前 `accepted` 只验收至少 24 次计划运行的运行器 `DONE` 比例与结果完整性，
`acceptance_scope=runner_status_only`。它不等同于上述端到端语义验收；目标身份与实际入篮
需要另行图像或独立评分复核，汇总中的 `semantic_review` 初始为 `PENDING`。
本文件列出的 bbox/SAM IoU 等是评测目标，当前批处理尚未自动计算这些真值指标。

