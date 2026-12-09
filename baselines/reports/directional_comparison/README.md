# 双方向固定源 baseline 结果

| 方向 | 本地适配 | N | 首轮 S/P | 最终 S/P | uncertain |
| --- | --- | ---: | ---: | ---: | ---: |
| PT→TF | dllens | 700 | 573/457 | 656/532 | 0 |
| PT→TF | gandalf | 700 | 94/85 | 94/85 | 0 |
| PT→TF | mirrorfuzz | 700 | 271/105 | 398/167 | 0 |
| TF→PT | dllens | 805 | 457/390 | 667/587 | 0 |
| TF→PT | gandalf | 805 | 184/169 | 184/169 | 0 |
| TF→PT | mirrorfuzz | 805 | 349/210 | 390/230 | 0 |

P 来自已归档的两位独立 agent 审核及后续裁决；后续人工裁决的来源另行记录。uncertain 不计入 P，也不视为已经证明 changed。各方向保留完整分母；原生 Gandalf 只有一次执行，不使用 LLM。

三项均为固定源迁移适配，非完整原始 fuzzing/DQN 复现。两方向的源 API 范围、反馈条件和执行接口存在已披露差异；TF→PT v3 修正检查器错误并按完整请求哈希复用响应。历史 CRAFT P 和用量来源不同，不作严格等预算排名。

[PT→TF 历史与新增对照](../fixed700/comparison.md) · [TF→PT 历史与新增对照](../fixed805/comparison.md)

[当前输出口径与50份独立复审](../output_policy_20261209/README.md)：新判断保留原记录，S、生成预算和token台账不变。

[2026-12-10 人工最终裁决](../human_adjudication_20261210/README.md)：93 份原 uncertain 程序中，第 88 例 preserved，其余 92 例 changed；单人整体裁决，未提供逐项技术理由，原 agent 判断保留。
