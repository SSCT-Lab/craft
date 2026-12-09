# PT→TF：700 例固定源输入对照

新结果来自本机实际调用和执行，历史行从固定的 CRAFT 提交读取。新 baseline 为明确标记的迁移适配。新 P 的审核来源单列；未完成项以 — 表示，不填零。独立 agent 审核不是人工金标准，也未重新审核历史 P。

| 方法 | 来源 / 阶段 | S / 700 | S/N | P | P/N | P/S | uncertain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| craft_original | upstream_historical / original | 490 | 70.00% | 407 | 58.14% | 83.06% | — |
| crossprobe_flash | upstream_historical / original | 478 | 68.29% | 367 | 52.43% | 76.78% | — |
| crossprobe_bert | upstream_historical / original | 176 | 25.14% | 153 | 21.86% | 86.93% | — |
| craft_merged | upstream_historical / merged_targeted_retries | 597 | 85.29% | 511 | 73.00% | 85.59% | — |
| tensorscope | upstream_historical / original | 337 | 48.14% | 282 | 40.29% | 83.68% | — |
| xamt | upstream_historical / original | 142 | 20.29% | 100 | 14.29% | 70.42% | — |
| gandalf_fixed_source_adaptation | local_actual_execution / native | 94 | 13.43% | 85 | 12.14% | 90.43% | 0 |
| dllens_fixed_source_adaptation | local_actual_execution / first | 573 | 81.86% | 457 | 65.29% | 79.76% | 0 |
| dllens_fixed_source_adaptation | local_actual_execution / with_feedback | 656 | 93.71% | 532 | 76.00% | 81.10% | 0 |
| mirrorfuzz_fixed_source_adaptation | local_actual_execution / first | 271 | 38.71% | 105 | 15.00% | 38.75% | 0 |
| mirrorfuzz_fixed_source_adaptation | local_actual_execution / with_feedback | 398 | 56.86% | 167 | 23.86% | 41.96% | 0 |

| 方法 / 阶段 | P 来源 | 请求尝试 | 已知 token | 未知用量请求 |
| --- | --- | ---: | ---: | ---: |
| craft_original / original | upstream_historical_labels | — | — | — |
| crossprobe_flash / original | upstream_historical_labels | — | — | — |
| crossprobe_bert / original | upstream_historical_labels | — | — | — |
| craft_merged / merged_targeted_retries | upstream_historical_labels | — | — | — |
| tensorscope / original | upstream_historical_labels | — | — | — |
| xamt / original | upstream_historical_labels | — | — | — |
| gandalf_fixed_source_adaptation / native | independent_agent | 0 | 0 | 0 |
| dllens_fixed_source_adaptation / first | independent_agent_with_human_adjudication | 700 | 1103832 | 4 |
| dllens_fixed_source_adaptation / with_feedback | independent_agent_with_human_adjudication | 907 | 1617813 | 5 |
| mirrorfuzz_fixed_source_adaptation / first | independent_agent_with_human_adjudication | 700 | 1402181 | 29 |
| mirrorfuzz_fixed_source_adaptation / with_feedback | independent_agent_with_human_adjudication | 1100 | 2259694 | 30 |

首轮和反馈后的 S 分别保留。请求数计客户端发起次数（包括无响应尝试，其是否到达服务端未知），修复行的 token 包括首轮和反馈；匹配/embedding 预处理另记。Gandalf 不用 LLM。响应未返回的请求仍计入发送数，其 token 无法补算；若各工具 summary.json 的 accounting_unknown=true，表中 token 只是已知下界。历史请求/token 未公开，不能从这张表得出同总预算的排名或显著性结论。

CRAFT merged 是原始成功加对 210 个失败样例的定向重试，不能冒充首轮。其 P 沿用上游标签，包含已知 torch.fmod 裁决错误。

[方法、假设和复跑命令](../../FIXED700.md)。每工具原始逐例结果、代码和请求由各结果目录的 verification.json 指向。

[700 例逐例对照 CSV](case_comparison.csv) 按原始 case ID 对齐全部方法，空白 P 表示尚未审核；新工具失败样例的 P=0 来自执行失败，并非完成了语义审核。

三项新 baseline 的首轮/最终 P 来自两份独立 agent 审核及后续裁决，逐程序证据见各结果目录 intent_review.json。uncertain 不计入 preserved，具体数量另列；同一模型体系的审查错误可能相关，路径也可能暴露方法。历史 P 没有按本轮重审，因此不作混合标签来源的严格排名。

[源端重放](source_replay/README.md)：700/700 均在本机执行成功；695 例数值一致，4 例没有可比较的存档输出，1 例未初始化内存值不同。该核查不改变目标端 S/P。

DLLens 官方发现范围只覆盖 573/700 例。按原始发现范围门禁统计（分母不变），首轮 S=470，反馈后 S=539；上表完整适配还包含范围扩展，不能当作原版能力。

同一范围投影的 P：首轮 389，反馈后 455，分母均为 700。

[2026-12-09 输出口径统一与独立复审](../output_policy_20261209/README.md)：允许已执行的逆布局恢复及受限表示等价；原审核和生成记录保留，新标签逐例可追溯。

[2026-12-10 人工最终裁决](../human_adjudication_20261210/README.md)：93 份原 uncertain 程序由用户整体裁决，第 88 例 preserved，其余 changed；逐项技术理由未提供，原判断保留。
