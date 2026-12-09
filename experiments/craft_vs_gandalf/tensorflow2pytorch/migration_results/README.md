# gandalf：TF→PT 固定源输入适配实测

本次运行完成 805/805 例，源 case ID 与公开冻结数据完全一致。首轮 S=184（22.86%），最终 S=184（22.86%）。P 的独立 agent 审核结果见 [审核说明](INTENT_REVIEW.md)。

2026-12-09 对全部 17 例 uncertain 逐项复核：12 例涉及原生输出与恢复布局诊断的返回边界，5 例涉及 torch.Size 与源 int32 Tensor 的类型边界；全部只有一次原生执行，没有 LLM 调用或重试。保留 P=152，逐例依据和六维判断标准见 [复核报告](../../../../baselines/reports/fixed805/gandalf_uncertain_audit/README.md)。

数值诊断一致 156 例，不等价于语义保持 P。失败分类：`{"no_native_counterpart": 554, "executed": 184, "target_execution_failed": 7, "unsupported_parameters": 31, "construction_failed": 2, "native_weight_binding_unavailable": 27}`。

这是本地固定源输入迁移适配，非原论文完整 fuzzing / DQN 实验。与 CRAFT 历史数据同样例、同框架版本，没有证明历史总 token/费用/时间相等；首轮与修复轮必须分开读。

[完整协议、来源及差异](../../../../baselines/FIXED805.md) · [统一对照表](../../../../baselines/reports/fixed805/comparison.md)

`case_results.csv` 为逐例结果，`campaign.json` 固定输入与实现，`audits.json` 和 `review_template.csv` 用于独立审核，`verification.json` 保存导出哈希和证据位置。原始请求/响应/目标程序/执行日志保存在 `baselines/runs/fixed805-20261208/gandalf`，没有凭证。

原始证据在作者环境打包为 `evidence.tar.gz`，Git 保存 `evidence_manifest.json`；源 fixture 使用公开数据目录。压缩包不入 Git，目前尚未发布下载，状态与恢复方式见 [分发说明](../../../../baselines/DISTRIBUTION.md)。获得压缩包后，用 `python -m baselines.fixed805_evidence verify --output 本结果目录` 验证包内每个文件。
