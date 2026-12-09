# 2026-12-10 人工最终裁决

用户原话：
> 除了88我认为是保留的，其他都改变了，全部标好，然后上传新数据

范围为原打标表和网页的 93 份独立程序（91 份涉及最终结果，另 2 份仅首轮）。编号按冻结的 numbered_index.json；第 88 例为 MirrorFuzz PT→TF torch.unsqueeze，review_id=d9a2429d2af9fd0eec98dcd0。

最终标签：1 preserved、92 changed、0 uncertain。用户只提供整体裁决，没有提供六维 checklist 或逐例技术理由。adjudications.json 的 checklist=null 明确表示未提供；不将旧 agent 检查结果伪装成人工填写。原逐项判断完整保留在各 intent_review.json 的 previous_review 中，human_adjudication 单独记录裁决来源。

此层裁决覆盖原 uncertain，不表示所有程序都完成了两份人工独立审核。各阶段按实际程序 review_id 归集，不同程序分别裁决；同一程序用于首轮和最终时复用同一裁决。CRAFT 及其他既有方法未重审，生成代码、S、预算、token 台账不变。

| 编号 | 方向 | 方法 | API | 阶段 | 最终标签 |
| ---: | --- | --- | --- | --- | --- |
| 1 | pytorch2tensorflow | dllens | torch.bucketize | final | changed |
| 2 | pytorch2tensorflow | dllens | torch.chain_matmul | final | changed |
| 3 | pytorch2tensorflow | dllens | torch.chain_matmul | final | changed |
| 4 | pytorch2tensorflow | dllens | torch.empty_strided | final, first | changed |
| 5 | pytorch2tensorflow | dllens | torch.empty_strided | final | changed |
| 6 | pytorch2tensorflow | dllens | torch.logdet | final, first | changed |
| 7 | pytorch2tensorflow | dllens | torch.logical_and | final, first | changed |
| 8 | pytorch2tensorflow | dllens | torch.logical_and | final, first | changed |
| 9 | pytorch2tensorflow | dllens | torch.logical_and | final, first | changed |
| 10 | pytorch2tensorflow | dllens | torch.logical_not | final, first | changed |
| 11 | pytorch2tensorflow | dllens | torch.logical_not | final, first | changed |
| 12 | pytorch2tensorflow | dllens | torch.logical_not | final, first | changed |
| 13 | pytorch2tensorflow | dllens | torch.logical_or | final, first | changed |
| 14 | pytorch2tensorflow | dllens | torch.logical_or | final, first | changed |
| 15 | pytorch2tensorflow | dllens | torch.logical_or | final, first | changed |
| 16 | pytorch2tensorflow | dllens | torch.logical_xor | final, first | changed |
| 17 | pytorch2tensorflow | dllens | torch.logical_xor | final, first | changed |
| 18 | pytorch2tensorflow | dllens | torch.logical_xor | final, first | changed |
| 19 | pytorch2tensorflow | dllens | torch.nn.ELU | final, first | changed |
| 20 | pytorch2tensorflow | dllens | torch.nn.ELU | final, first | changed |
| 21 | pytorch2tensorflow | dllens | torch.nn.ELU | final, first | changed |
| 22 | pytorch2tensorflow | dllens | torch.nn.Hardtanh | final, first | changed |
| 23 | pytorch2tensorflow | dllens | torch.nn.Hardtanh | final, first | changed |
| 24 | pytorch2tensorflow | dllens | torch.nn.Hardtanh | final, first | changed |
| 25 | pytorch2tensorflow | dllens | torch.nn.LeakyReLU | final, first | changed |
| 26 | pytorch2tensorflow | dllens | torch.nn.LeakyReLU | final, first | changed |
| 27 | pytorch2tensorflow | dllens | torch.nn.LeakyReLU | final, first | changed |
| 28 | pytorch2tensorflow | dllens | torch.nn.ReLU | final, first | changed |
| 29 | pytorch2tensorflow | dllens | torch.nn.ReLU | final, first | changed |
| 30 | pytorch2tensorflow | dllens | torch.nn.ReLU | final, first | changed |
| 31 | pytorch2tensorflow | dllens | torch.nn.ReLU6 | final, first | changed |
| 32 | pytorch2tensorflow | dllens | torch.nn.ReLU6 | final, first | changed |
| 33 | pytorch2tensorflow | dllens | torch.nn.ReLU6 | final, first | changed |
| 34 | pytorch2tensorflow | dllens | torch.nn.functional.batch_norm | final | changed |
| 35 | pytorch2tensorflow | dllens | torch.nn.functional.batch_norm | final | changed |
| 36 | pytorch2tensorflow | dllens | torch.nn.functional.dropout | final | changed |
| 37 | pytorch2tensorflow | dllens | torch.nn.functional.dropout | final | changed |
| 38 | pytorch2tensorflow | dllens | torch.nn.functional.elu | final, first | changed |
| 39 | pytorch2tensorflow | dllens | torch.nn.functional.elu | final, first | changed |
| 40 | pytorch2tensorflow | dllens | torch.nn.functional.elu | final, first | changed |
| 41 | pytorch2tensorflow | dllens | torch.nn.functional.elu_ | final, first | changed |
| 42 | pytorch2tensorflow | dllens | torch.nn.functional.leaky_relu_ | final, first | changed |
| 43 | pytorch2tensorflow | dllens | torch.nn.functional.leaky_relu_ | final, first | changed |
| 44 | pytorch2tensorflow | dllens | torch.nn.functional.relu | final, first | changed |
| 45 | pytorch2tensorflow | dllens | torch.nn.functional.relu | final, first | changed |
| 46 | pytorch2tensorflow | dllens | torch.nn.functional.relu | final, first | changed |
| 47 | pytorch2tensorflow | dllens | torch.nn.functional.threshold | final, first | changed |
| 48 | pytorch2tensorflow | dllens | torch.stack | final, first | changed |
| 49 | pytorch2tensorflow | dllens | torch.stack | final, first | changed |
| 50 | pytorch2tensorflow | mirrorfuzz | torch.empty_strided | final, first | changed |
| 51 | pytorch2tensorflow | mirrorfuzz | torch.empty_strided | final, first | changed |
| 52 | pytorch2tensorflow | mirrorfuzz | torch.logdet | final | changed |
| 53 | pytorch2tensorflow | mirrorfuzz | torch.logdet | final | changed |
| 54 | pytorch2tensorflow | mirrorfuzz | torch.logical_and | final, first | changed |
| 55 | pytorch2tensorflow | mirrorfuzz | torch.logical_and | final, first | changed |
| 56 | pytorch2tensorflow | mirrorfuzz | torch.logical_and | final, first | changed |
| 57 | pytorch2tensorflow | mirrorfuzz | torch.logical_not | final, first | changed |
| 58 | pytorch2tensorflow | mirrorfuzz | torch.logical_not | final, first | changed |
| 59 | pytorch2tensorflow | mirrorfuzz | torch.logical_or | final, first | changed |
| 60 | pytorch2tensorflow | mirrorfuzz | torch.logical_or | final, first | changed |
| 61 | pytorch2tensorflow | mirrorfuzz | torch.logical_or | final, first | changed |
| 62 | pytorch2tensorflow | mirrorfuzz | torch.logical_xor | final, first | changed |
| 63 | pytorch2tensorflow | mirrorfuzz | torch.logical_xor | final, first | changed |
| 64 | pytorch2tensorflow | mirrorfuzz | torch.logical_xor | final, first | changed |
| 65 | pytorch2tensorflow | mirrorfuzz | torch.nn.ELU | final, first | changed |
| 66 | pytorch2tensorflow | mirrorfuzz | torch.nn.ELU | final, first | changed |
| 67 | pytorch2tensorflow | mirrorfuzz | torch.nn.ELU | final, first | changed |
| 68 | pytorch2tensorflow | mirrorfuzz | torch.nn.LeakyReLU | final, first | changed |
| 69 | pytorch2tensorflow | mirrorfuzz | torch.nn.LeakyReLU | final, first | changed |
| 70 | pytorch2tensorflow | mirrorfuzz | torch.nn.LeakyReLU | final, first | changed |
| 71 | pytorch2tensorflow | mirrorfuzz | torch.nn.ReLU | final, first | changed |
| 72 | pytorch2tensorflow | mirrorfuzz | torch.nn.ReLU | final, first | changed |
| 73 | pytorch2tensorflow | mirrorfuzz | torch.nn.ReLU | final, first | changed |
| 74 | pytorch2tensorflow | mirrorfuzz | torch.nn.ReLU6 | final, first | changed |
| 75 | pytorch2tensorflow | mirrorfuzz | torch.nn.ReLU6 | final, first | changed |
| 76 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.batch_norm | final, first | changed |
| 77 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.batch_norm | final, first | changed |
| 78 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.batch_norm | final, first | changed |
| 79 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.dropout | final, first | changed |
| 80 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.elu | final, first | changed |
| 81 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.elu | final, first | changed |
| 82 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.elu | final, first | changed |
| 83 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.elu_ | final, first | changed |
| 84 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.leaky_relu_ | final | changed |
| 85 | pytorch2tensorflow | mirrorfuzz | torch.nn.functional.relu | final | changed |
| 86 | pytorch2tensorflow | mirrorfuzz | torch.stack | final | changed |
| 87 | pytorch2tensorflow | mirrorfuzz | torch.stack | final, first | changed |
| 88 | pytorch2tensorflow | mirrorfuzz | torch.unsqueeze | final | preserved |
| 89 | tensorflow2pytorch | dllens | tf.linalg.lstsq | final | changed |
| 90 | tensorflow2pytorch | dllens | tf.math.approx_max_k | final | changed |
| 91 | tensorflow2pytorch | mirrorfuzz | tf.linalg.lstsq | final, first | changed |
| 92 | pytorch2tensorflow | dllens | torch.empty_strided | first | changed |
| 93 | tensorflow2pytorch | dllens | tf.linalg.lstsq | first | changed |

[原始裁决及材料哈希](adjudications.json) · [编号索引](numbered_index.json) · [逐项变化](changes.json) · [论文数据](paper_data.json) · [统一对比](../directional_comparison/README.md)

重建：`python -m baselines.human_adjudication --apply`，再依次执行 `python -m baselines.fixed700_report`、`python -m baselines.fixed805_report`、`python -m baselines.directional_report`、`python -m baselines.paper_baseline_data`。原 `output_policy_review --apply` 也会在归档 agent 层后自动应用此人工层，避免重建覆盖最新裁决。

## 补充的两份历史程序

用户另提供 CRAFT 和 CrossProbe Flash 的 TF→PT tf.clip_by_value 材料，并明确要求“这两个case是保留的，改一下”。两者的 case_id 均为 tfpt-5e21b26016dfb6ac，原审查 ID 分别为 8c4a7bf685a83f8157bc3c4f、591d10373508a8545ba62b9f。它们不属于上述 93 份编号集合。

此次明确指示覆盖此前保持 CRAFT 统计不动的要求，仅调整该程序：CRAFT 完整活动 P=625→626，CrossProbe Flash P=558→559，U 均为 0。CRAFT 早期检查点复用了同一候选，P=524→525；三个比较目录的重复 CRAFT 行同步更新，不重复计入总体。原数值不一致事实和原标签继续保留。

合计覆盖 95 份独立目标程序：3 preserved、92 changed。单人整体裁决、逐项检查与技术理由未提供的来源限制不变。

[两例补充裁决及旧统计](historical_adjudications.json) · [CRAFT 标记材料](supplemental_materials/TF-to-PT-CRAFT-tfpt-5e21b26016dfb6ac.md) · [CrossProbe Flash 标记材料](supplemental_materials/TF-to-PT-CrossProbe-Flash-tfpt-5e21b26016dfb6ac.md)

[全部 95 份标签 CSV](labels.csv) · [已填写网页、Excel 与原始证据包](human_review_package.zip) · [逐例和汇总校验](verification.json)。证据包中的网页和 Excel 保持原 93 例编号，额外两例在 supplemental_materials 文件夹中，避免改变旧编号含义。
