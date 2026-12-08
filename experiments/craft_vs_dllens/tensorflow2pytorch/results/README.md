# dllens：TF→PT 固定源输入适配实测

本次运行完成 805/805 例，源 case ID 与公开冻结数据完全一致。首轮 S=457（56.77%），最终 S=667（82.86%）。P 的独立 agent 审核结果见 [审核说明](INTENT_REVIEW.md)。

数值诊断一致 600 例，不等价于语义保持 P。失败分类：`{"executed": 667, "execution_failed": 66, "target_code_rejected": 68, "generation_transport_error": 3, "response_format_error": 1}`。

这是本地固定源输入迁移适配，非原论文完整 fuzzing / DQN 实验。与 CRAFT 历史数据同样例、同框架版本，没有证明历史总 token/费用/时间相等；首轮与修复轮必须分开读。

[完整协议、来源及差异](../../../../baselines/FIXED805.md) · [统一对照表](../../../../baselines/reports/fixed805/comparison.md)

`case_results.csv` 为逐例结果，`campaign.json` 固定输入与实现，`audits.json` 和 `review_template.csv` 用于独立审核，`verification.json` 保存导出哈希和证据位置。原始请求/响应/目标程序/执行日志保存在 `baselines/runs/fixed805-20261208-v3/dllens`，没有凭证。

原始证据在作者环境打包为 `evidence.tar.gz`，Git 保存 `evidence_manifest.json`；源 fixture 使用公开数据目录。压缩包不入 Git，目前尚未发布下载，状态与恢复方式见 [分发说明](../../../../baselines/DISTRIBUTION.md)。获得压缩包后，用 `python -m baselines.fixed805_evidence verify --output 本结果目录` 验证包内每个文件。

其中 3 例有未收到响应的请求，3 例因此在中断时未保留可执行目标。805/805 表示全部样例已有终态；不能把传输中断解释为方法的语义失败。未知 token 不估填。

官方 API 发现范围覆盖 788/805 例。按这一源端门禁进行统计、分母仍为 805 时，首轮 S=449，反馈后 S=658。这是同次运行的范围投影，不是另一次原版 fuzzing 实验；完整适配的额外能力不能归给原版。

v2已区分数值不一致与比较不可用；未知比较未触发反馈。旧PT→TF v1记录保持不变。

v3 修正了无害类型诊断被静态门禁误拒的问题，按完整请求哈希复用已有响应，没有丢弃并重发原首轮候选；未回复请求仍未知。未采用的旧反馈另列为实际额外开销，不计入成绩阶段，也不从总用量中省略。[更正与记账依据](../../../../baselines/reports/fixed805/harness_v2/README.md)。
