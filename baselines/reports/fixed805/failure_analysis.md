# TF→PT 失败分类与执行接口限制

| 方法 | 终态 | 例数 |
| --- | --- | ---: |
| dllens | executed | 667 |
| dllens | execution_failed | 66 |
| dllens | target_code_rejected | 68 |
| dllens | generation_transport_error | 3 |
| dllens | response_format_error | 1 |
| gandalf | no_native_counterpart | 554 |
| gandalf | executed | 184 |
| gandalf | target_execution_failed | 7 |
| gandalf | unsupported_parameters | 31 |
| gandalf | construction_failed | 2 |
| gandalf | native_weight_binding_unavailable | 27 |
| mirrorfuzz | target_code_rejected | 368 |
| mirrorfuzz | executed | 390 |
| mirrorfuzz | execution_failed | 45 |
| mirrorfuzz | generation_transport_error | 2 |

下面是被本地静态门禁拒绝的最终候选；每例只列检查器首先报告的原因，不表示已枚举所有代码问题。它们仍保留在 805 分母中，但不能解释为语义审核证明失败。

| 方法 | 检查器原因 | 例数 |
| --- | --- | ---: |
| dllens | Private or unsupported target import | 43 |
| dllens | Unsupported target import | 11 |
| dllens | Generated targets must use the frozen tensor loader | 14 |
| mirrorfuzz | Private or unsupported target import | 355 |
| mirrorfuzz | Generated targets must use the frozen tensor loader | 13 |

本地生成接口要求 `tensor(key)` 读取冻结输入，并限制导入、外部文件读取和私有属性。例如照搬源程序的 Path/np.load 可能在实际运算前被拒绝；这反映迁移提示词与执行接口的适配能力。CRAFT 历史结果没有通过该门禁重跑，因而不能把全部 S 差异归因于原论文算法。

传输中断保留终态和未知用量，没有据此补发请求；执行失败的 P=0 不意味着对其完成了语义审核。可执行样例的 changed/uncertain 见独立审核结果，未与这里的失败类型混为一类。

[逐例原因、来源及哈希](failure_analysis.json) · [协议与假设](../../FIXED805.md)
