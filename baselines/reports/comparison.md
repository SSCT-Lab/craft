# CRAFT 与新增 baseline 评估接入

2026-12-03 固定源输入迁移实验另见 [700 例 PT→TF 对照表](fixed700/comparison.md)。以下状态指完整 fuzzing 接入，不能用来否定已完成的固定源迁移实测。

当前没有完成同版本、同范围、同预算的正式实验，不能据此排名。`—` 表示未测量，不表示零。

## 新增 baseline

| 工具 | 实现配置 | 状态 | 单位 | 生成测试 | 有效测试 | 候选告警 | 确认 bug |
|---|---|---|---|---:|---:|---:|---:|
| dllens | legacy_unrecorded | blocked | api_test | — | — | — | — |
| gandalf | legacy_unrecorded | blocked | model_test | — | — | — | — |
| mirrorfuzz | legacy_unrecorded | blocked | api_test | — | — | — | — |

## 已有 CRAFT 历史数据

以下是每方向最新的已保存分析报告，日期不同，包含修复/变异迭代；不是新实验，也不是独立有效测试或确认 bug 数。

| 方向 | 算子 | 执行迭代 | 得到比较结果的迭代 | 不一致迭代 |
|---|---:|---:|---:|---:|
| ms_pd_test | 199 | 3840 | 1844 | 385 |
| ms_pt_test | 239 | 4586 | 2413 | 424 |
| ms_tf_test | 214 | 4043 | 2027 | 379 |
| pd_ms_test | 221 | 4368 | 3034 | 658 |
| pd_pt_test | 277 | 5448 | 4188 | 521 |
| pd_tf_test | 210 | 4076 | 2806 | 765 |
| pt_ms_test | 403 | 3183 | 1558 | 279 |
| pt_pd_test | 420 | 3329 | 2137 | 554 |
| pt_tf_test | 366 | 3002 | 1546 | 513 |
| tf_ms_test | 97 | 1822 | 1034 | 248 |
| tf_pd_test | 114 | 2269 | 1539 | 330 |
| tf_pt_test | 128 | 2501 | 1573 | 468 |

## 本机组件验证

下列记录验证缓存接口、发布样例和示例模型。正式比较仍使用上表中的同预算运行指标。

- [mirrorfuzz 验证记录](reimplementation/mirror_real_cache.json)
- [dllens 验证记录](reimplementation/dllens_sample_replay.json)
- [gandalf 验证记录](reimplementation/gandalf_example_replay.json)

## 运行前缺口

- dllens: codes/logger/logger.py; codes/catcher/constraint_catcher_from_error.py; codes/catcher/type_catcher_from_doc.py; codes/mutation/input_mutator.py; utils/static_analysis_utils.py; MainTester; ConstraintSolver; SampleConstraintCatcher; Tensor; sample_input_prob; Boolean; Int; Float; String; NONE; LIST; InputConvertor; ConstraintSolver.solve; ConstraintSolver.validate_constraint
- gandalf: preliminary_trials/env/cnn.py
- mirrorfuzz: MirrorFuzz/src/APIsMatcher/results/target_filtered.json; MirrorFuzz/src/APIsMatcher/results/pytorch_name/tensorflow; MirrorFuzz/src/APIsMatcher/results/pytorch_para/tensorflow; MirrorFuzz/src/APIsMatcher/results/pytorch_desc/tensorflow; MirrorFuzz/src/APIsMatcher/results/tensorflow_name/pytorch; MirrorFuzz/src/APIsMatcher/results/tensorflow_para/pytorch; MirrorFuzz/src/APIsMatcher/results/tensorflow_desc/pytorch; MirrorFuzz/src/IdentifyAPIs/result/pytorch/Qwen2-7B-Instruct-AWQ-leven-tf-relocate; MirrorFuzz/src/IdentifyAPIs/result/tensorflow/Qwen2-7B-Instruct-AWQ-leven-tf-relocate; MirrorFuzz/src/APIsMatcher/results/pytorch_name/pytorch; MirrorFuzz/src/APIsMatcher/results/pytorch_para/pytorch; MirrorFuzz/src/APIsMatcher/results/pytorch_desc/pytorch; MirrorFuzz/src/APIsMatcher/results/tensorflow_name/tensorflow; MirrorFuzz/src/APIsMatcher/results/tensorflow_para/tensorflow; MirrorFuzz/src/APIsMatcher/results/tensorflow_desc/tensorflow

JSON/CSV 已包含 LLM 请求数、已知 token、用量是否完整、估算费用及停止原因；缺少测量时保持空值，历史结果不能补算为零成本。

还需固定框架/LLM版本、共同算子语义审计、数据快照与历史 bug 截止日期；补充统一覆盖率、原生结果事件导出、候选去重和维护者确认记录。完整要求见 baselines/README.md。
