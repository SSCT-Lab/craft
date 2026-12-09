# mirrorfuzz：TF→PT 固定源输入适配实测

本次运行完成 805/805 例，源 case ID 与公开冻结数据完全一致。首轮 S=349（43.35%），最终 S=390（48.45%）。P 的独立 agent 审核结果见 [审核说明](INTENT_REVIEW.md)。

数值诊断一致 238 例，不等价于语义保持 P。失败分类：`{"target_code_rejected": 368, "executed": 390, "execution_failed": 45, "generation_transport_error": 2}`。

这是本地固定源输入迁移适配，非原论文完整 fuzzing / DQN 实验。与 CRAFT 历史数据同样例、同框架版本，没有证明历史总 token/费用/时间相等；首轮与修复轮必须分开读。

[完整协议、来源及差异](../../../../baselines/FIXED805.md) · [统一对照表](../../../../baselines/reports/fixed805/comparison.md)

`case_results.csv` 为逐例结果，`campaign.json` 固定输入与实现，`audits.json` 和 `review_template.csv` 用于独立审核，`verification.json` 保存导出哈希和证据位置。原始请求/响应/目标程序/执行日志保存在 `baselines/runs/fixed805-20261208-v3/mirrorfuzz`，没有凭证。

原始证据在作者环境打包为 `evidence.tar.gz`，Git 保存 `evidence_manifest.json`；源 fixture 使用公开数据目录。压缩包不入 Git，目前尚未发布下载，状态与恢复方式见 [分发说明](../../../../baselines/DISTRIBUTION.md)。获得压缩包后，用 `python -m baselines.fixed805_evidence verify --output 本结果目录` 验证包内每个文件。

其中 2 例有未收到响应的请求，2 例因此在中断时未保留可执行目标。805/805 表示全部样例已有终态；不能把传输中断解释为方法的语义失败。未知 token 不估填。
