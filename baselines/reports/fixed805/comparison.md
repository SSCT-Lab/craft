# TF→PT：805 例固定源输入对照

新结果来自本机实际调用和执行，历史行从固定的 CRAFT 提交读取。新 baseline 为明确标记的迁移适配。新 P 的审核来源单列；未完成项以 — 表示，不填零。独立 agent 审核不是人工金标准，历史 P 未全量重审；两份 tf.clip_by_value 程序另有人工最终裁决。

| 方法 | 来源 / 阶段 | S / 805 | S/N | P | P/N | P/S | uncertain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| craft_merged | upstream_historical_with_human_adjudication / merged_targeted_retries | 691 | 85.84% | 626 | 77.76% | 90.59% | 0 |
| craft_mapping_completed | upstream_historical_with_human_adjudication / original | 586 | 72.80% | 525 | 65.22% | 89.59% | 0 |
| crossprobe_flash | upstream_historical_with_human_adjudication / original | 597 | 74.16% | 559 | 69.44% | 93.63% | 0 |
| crossprobe_bert_diagnostic | upstream_historical / original | 441 | 54.78% | 418 | 51.93% | 94.78% | — |
| tensorscope | upstream_historical / original | 375 | 46.58% | 343 | 42.61% | 91.47% | — |
| xamt | upstream_historical / original | 251 | 31.18% | 150 | 18.63% | 59.76% | — |
| gandalf_fixed_source_adaptation | local_actual_execution / native | 184 | 22.86% | 169 | 20.99% | 91.85% | 0 |
| dllens_fixed_source_adaptation | local_actual_execution / first | 457 | 56.77% | 390 | 48.45% | 85.34% | 0 |
| dllens_fixed_source_adaptation | local_actual_execution / with_feedback | 667 | 82.86% | 587 | 72.92% | 88.01% | 0 |
| mirrorfuzz_fixed_source_adaptation | local_actual_execution / first | 349 | 43.35% | 210 | 26.09% | 60.17% | 0 |
| mirrorfuzz_fixed_source_adaptation | local_actual_execution / with_feedback | 390 | 48.45% | 230 | 28.57% | 58.97% | 0 |

| 方法 / 阶段 | P 来源 | 请求尝试 | 已知 token | 未知用量请求 |
| --- | --- | ---: | ---: | ---: |
| craft_merged / merged_targeted_retries | upstream_labels_with_human_adjudication | — | — | — |
| craft_mapping_completed / original | upstream_labels_with_human_adjudication | — | — | — |
| crossprobe_flash / original | upstream_labels_with_human_adjudication | — | — | — |
| crossprobe_bert_diagnostic / original | upstream_historical_labels | — | — | — |
| tensorscope / original | upstream_historical_labels | — | — | — |
| xamt / original | upstream_historical_labels | — | — | — |
| gandalf_fixed_source_adaptation / native | independent_agent | 0 | 0 | 0 |
| dllens_fixed_source_adaptation / first | independent_agent_with_human_adjudication | 807 | 1200261 | 3 |
| dllens_fixed_source_adaptation / with_feedback | independent_agent_with_human_adjudication | 1207 | 2030385 | 3 |
| mirrorfuzz_fixed_source_adaptation / first | independent_agent_with_human_adjudication | 806 | 1369337 | 1 |
| mirrorfuzz_fixed_source_adaptation / with_feedback | independent_agent_with_human_adjudication | 1261 | 2250911 | 2 |

首轮和反馈后的 S 分别保留。请求数计客户端发起次数（包括无响应尝试，其是否到达服务端未知），修复行的 token 包括首轮和反馈；匹配/embedding 预处理另记。Gandalf 不用 LLM。响应未返回的请求仍计入发送数，其 token 无法补算；若各工具 summary.json 的 accounting_unknown=true，表中 token 只是已知下界。历史请求/token 未公开，不能从这张表得出同总预算的排名或显著性结论。

CRAFT merged 是原始成功加对 219 个失败样例的定向重试，不能冒充首轮。其 P 沿用上游标签，仅 tf.clip_by_value 按用户补充裁决计入 preserved。

[方法、假设和复跑命令](../../FIXED805.md)。每工具原始逐例结果、代码和请求由各结果目录的 verification.json 指向。

[失败分类与执行接口限制](failure_analysis.md) 单列静态门禁拒绝、执行失败和传输中断，避免把适配接口限制误当成已证明的语义错误。

[805 例逐例对照 CSV](case_comparison.csv) 按原始 case ID 对齐全部方法，空白 P 表示尚未审核；新工具失败样例的 P=0 来自执行失败，并非完成了语义审核。

三项新 baseline 的首轮/最终 P 来自两份独立 agent 审核及后续裁决，逐程序证据见各结果目录 intent_review.json。uncertain 不计入 preserved，具体数量另列；同一模型体系的审查错误可能相关，路径也可能暴露方法。历史 P 没有按本轮全量重审，因此不作混合标签来源的严格排名。

源端重放：805/805 本机执行成功；这是环境与数值诊断，不改变冻结分母或目标 P。

DLLens 官方发现范围只覆盖 788/805 例。按原始发现范围门禁统计（分母不变），首轮 S=449，反馈后 S=658；上表完整适配还包含范围扩展，不能当作原版能力。

同一范围投影的 P：首轮 390，反馈后 586，分母均为 805。

[2026-12-09 输出口径统一与独立复审](../output_policy_20261209/README.md)：允许已执行的逆布局恢复及受限表示等价；原审核和生成记录保留，新标签逐例可追溯。

[2026-12-10 人工最终裁决](../human_adjudication_20261210/README.md)：93 份原 uncertain 程序由用户整体裁决，第 88 例 preserved，其余 changed；逐项技术理由未提供，原判断保留。
