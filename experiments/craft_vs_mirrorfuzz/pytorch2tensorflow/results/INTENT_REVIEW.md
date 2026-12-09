# 意图审核与人工最终裁决

原两位独立 agent 的逐项判断保留在 previous_review。本轮按用户 2026-12-10 的最终人工判断覆盖待审程序：第 88 例 preserved，其余 changed。用户未提供逐项检查或技术理由，因此 human_adjudication.checklist 为 null，不伪造 pass/fail。

| 阶段 | S | P | P/N | P/S | changed | uncertain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 271 | 105 | 15.00% | 38.75% | 166 | 0 |
| final | 398 | 167 | 23.86% | 41.96% | 231 | 0 |

[完整编号、人工声明与数据来源](../../../../baselines/reports/human_adjudication_20261210/README.md)。此裁决为单人整体判断，不等同于新增两份独立逐项审核；历史 CRAFT P 未重新审核。生成程序、执行成功 S、预算及 token 台账不变。
