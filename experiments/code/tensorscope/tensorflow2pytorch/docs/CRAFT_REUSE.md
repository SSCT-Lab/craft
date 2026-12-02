# CRAFT既有记录复用审查

当前参照：`extensions/matcher_ablation_20261117/results/p1` 的 `craft_completed_map`，即用户指定的 **CRAFT：映射补齐版**。只读导入，未执行CRAFT。

## 固定小批量

| case_id | TensorFlow API | seed_index |
|---|---|---|
| tfpt-90815135ff6461bf | tf.broadcast_to | 3 |
| tfpt-a399b1794ebf10f9 | tf.cast | 0 |
| tfpt-2edb0e5c153cd7cf | tf.concat | 1 |
| tfpt-fb73d91ac70f8fd0 | tf.math.abs | 0 |
| tfpt-28d457167e0820d7 | tf.math.equal | 0 |
| tfpt-d9514639ab48471a | tf.math.reduce_sum | 0 |
| tfpt-81a6369c5f6195ad | tf.nn.conv2d | 0 |
| tfpt-23faa053ebb5851b | tf.nn.max_pool | 0 |
| tfpt-337a02ebe45bd6af | tf.nn.relu | 0 |
| tfpt-f910c7d2c5364dc1 | tf.reshape | 0 |
| tfpt-f55f887eb38859bd | tf.transpose | 0 |
| tfpt-adf2c1f56ad97901 | tf.bitcast | 0 |

这些任务来自既有小批量，全部保留；不按TensorScope支持与否筛选。原输入已复制并逐文件校验。

## 主版本选择

按用户指定，主比较采用映射补齐版，N=12、S=12、MSR=100%、P=11；TensorScope沿用V2的S=10、MSR=83.33%、P=10。逐条校验源case_id与四份源工件，不能只修改表格数字。

原始CRAFT完整方法记录`pilot_v4_20261117_v3_run`继续保留，作为准备/源输入冻结的历史依据；原比较报告归档于 `results/pilot_v2_20261117/comparison_history/original_craft/`。当前参照由 `configs/comparison_reference.json` 指定，新来源由 `data/craft_mapping_completed/manifest.json` 校验。所有方法结果、审查和原输入均复用，不重新运行。

## 全量缺口

完整原始universe为1053条。当前可核验同口径CRAFT记录仅12条；全量主对比尚不具备历史记录与共同源资格。不得重跑CRAFT补齐，不得将缺失记录当方法失败。

## 不可变证据

data/craft_reuse_manifest.json保存所有快照SHA256、原始权威文件指纹、方法调度配置、模型及源码锁；validate_reuse复核derived和原始快照。归档source.py保留历史绝对路径，适配器必须显式绑定复制后的source.npz。

当前比较复算命令：`.venv/Scripts/python.exe -B -X utf8 tools/recompute_comparison.py --run-name pilot_v2_20261117`，随后调用`tools/write_pilot_report.py`生成表格。
