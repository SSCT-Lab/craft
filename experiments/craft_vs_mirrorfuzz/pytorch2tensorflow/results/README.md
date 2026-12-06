# mirrorfuzz：PT→TF 固定源输入适配实测

本次运行完成 700/700 例，源 case ID 与公开冻结数据完全一致。首轮 S=271（38.71%），最终 S=398（56.86%）。P 的独立 agent 审核结果见 [审核说明](INTENT_REVIEW.md)。

数值诊断一致 202 例，不等价于语义保持 P。失败分类：`{"executed": 398, "execution_failed": 268, "generation_transport_timeout": 22, "generation_transport_error": 5, "generation_interrupted": 2, "target_code_rejected": 5}`。

这是本地固定源输入迁移适配，非原论文完整 fuzzing / DQN 实验。与 CRAFT 历史数据同样例、同框架版本，没有证明历史总 token/费用/时间相等；首轮与修复轮必须分开读。

[完整协议、来源及差异](../../../../baselines/FIXED700.md) · [统一对照表](../../../../baselines/reports/fixed700/comparison.md)

`case_results.csv` 为逐例结果，`campaign.json` 固定输入与实现，`audits.json` 和 `review_template.csv` 用于独立审核，`verification.json` 保存导出哈希和证据位置。原始请求/响应/目标程序/执行日志保存在 `baselines/runs/fixed700-20261203/mirrorfuzz`，没有凭证。

`evidence.tar.gz` 和 `evidence_manifest.json` 提供可携带的原始证据；源 fixture 使用公开数据目录。用 `python -m baselines.fixed700_evidence verify --output 本结果目录` 验证包内每个文件。

其中 30 例有未收到响应的请求，30 例因此在中断时未保留可执行目标。700/700 表示全部样例已有终态；不能把传输中断解释为方法的语义失败。未知 token 不估填。
