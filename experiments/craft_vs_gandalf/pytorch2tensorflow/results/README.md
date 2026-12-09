# gandalf：PT→TF 固定源输入适配实测

本次运行完成 700/700 例，源 case ID 与公开冻结数据完全一致。首轮 S=94（13.43%），最终 S=94（13.43%）。P 的独立 agent 审核结果见 [审核说明](INTENT_REVIEW.md)。

数值诊断一致 91 例，不等价于语义保持 P。失败分类：`{"no_native_counterpart": 495, "executed": 94, "unsupported_parameters": 96, "construction_failed": 5, "native_weight_binding_unavailable": 10}`。

这是本地固定源输入迁移适配，非原论文完整 fuzzing / DQN 实验。与 CRAFT 历史数据同样例、同框架版本，没有证明历史总 token/费用/时间相等；首轮与修复轮必须分开读。

[完整协议、来源及差异](../../../../baselines/FIXED700.md) · [统一对照表](../../../../baselines/reports/fixed700/comparison.md)

`case_results.csv` 为逐例结果，`campaign.json` 固定输入与实现，`audits.json` 和 `review_template.csv` 用于独立审核，`verification.json` 保存导出哈希和证据位置。原始请求/响应/目标程序/执行日志保存在 `baselines/runs/fixed700-20261203/gandalf`，没有凭证。

`evidence.tar.gz` 和 `evidence_manifest.json` 提供可携带的原始证据；源 fixture 使用公开数据目录。用 `python -m baselines.fixed700_evidence verify --output 本结果目录` 验证包内每个文件。
