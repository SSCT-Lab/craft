# mirrorfuzz 独立 agent 语义审核

两位独立审查 agent 分别读取同一源/目标证据；结果不是人工金标准。审核输入与输出均保存哈希。

| 阶段 | S | P | P/N | P/S | changed | uncertain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 271 | 105 | 15.00% | 38.75% | 133 | 33 |
| final | 398 | 166 | 23.71% | 41.71% | 193 | 39 |

uncertain 表示证据不足，不计入 preserved，也不应解释为已经证明 changed。首轮和反馈后不同程序分别审核；同一程序复用同一审核证据。

`intent_review.json` 包含逐程序的两份判断、必要裁决及证据路径；原始生成活动和 raw summary 未改写。旧 audits.json/review_template.csv 是生成阶段材料，最终标签以 intent_review.json 为准。

两位 agent 属于相同模型体系，错误可能相关；路径可能暴露方法，没有宣称严格盲审。历史 CRAFT 等 P 未按本轮重新审核，不能将混合来源的 P 当作同一人工金标准或直接用于严格优劣排名。

当前标签含 [2026-12-09 输出口径复审](../../../../baselines/reports/output_policy_20261209/README.md)。原协议、原判断和证据包仍保留；本轮新增判断与旧判断通过 previous_review 关联。
