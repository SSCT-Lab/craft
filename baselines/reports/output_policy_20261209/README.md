# CRAFT 输出口径统一及双方向复审

本轮明确实际执行管线的最终观测输出：计入已执行的逆布局恢复，允许有序 list/tuple 包装及形状元数据表示等价；六维语义检查仍需全部通过。这是公开的本地协议修订，不能声称历史 CRAFT 标签已经统一重审。

两位独立 agent 复审 50 份程序，包括 Gandalf TF→PT 17 份和 PT→TF 15 份，以及其他方法的 18 份同类候选。没有新增生成请求，没有改变 S 或任何冻结生成/执行程序。原始审核及证据压缩包保持原样，新判断以本目录文件作为版本化覆盖。

| 方向 | 方法 | 用例 | API | 旧标签 | 新标签 | 阶段 |
| --- | --- | --- | --- | --- | --- | --- |
| fixed700 | dllens | pttf-ff1bb6f9a71ad8ec | torch.broadcast_shapes | changed | preserved | final |
| fixed700 | gandalf | pttf-607dc72384217e08 | torch.nn.AdaptiveAvgPool2d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-718d9a8841ae43a9 | torch.nn.AdaptiveAvgPool2d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-4353c8cfbd19eec6 | torch.nn.AdaptiveAvgPool2d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-eb8e48a44181b7be | torch.nn.AvgPool1d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-eef936c1464724a7 | torch.nn.AvgPool3d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-c7e9b52907388026 | torch.nn.UpsamplingNearest2d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-82b57c89896cd282 | torch.nn.ZeroPad2d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-2be6edcb773e42a4 | torch.nn.ZeroPad2d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-fe18f75cce9d228d | torch.nn.functional.adaptive_avg_pool2d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-29e11766c6c3a2c5 | torch.nn.functional.adaptive_avg_pool2d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-256e850136d2afac | torch.nn.functional.adaptive_avg_pool2d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-5ca7a0bbc619ab0e | torch.nn.functional.avg_pool1d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-0b3f45c786c565b3 | torch.nn.functional.avg_pool1d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-700e6afef692b77a | torch.nn.functional.avg_pool3d | uncertain | preserved | final |
| fixed700 | gandalf | pttf-4047099b1b9c50d5 | torch.nn.functional.avg_pool3d | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-4969877b55487f13 | tf.nn.avg_pool | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-b7687c02bc52ec41 | tf.nn.avg_pool | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-d58ab744feaac2a8 | tf.nn.avg_pool | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-9ff2948d5e2f8cf5 | tf.nn.avg_pool3d | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-0232c654f66b53c1 | tf.nn.avg_pool3d | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-0a2b870708e303c2 | tf.nn.avg_pool3d | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-0df65dcdae57df05 | tf.nn.max_pool | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-1fd967ece6095214 | tf.nn.max_pool3d | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-0adbb190407ac937 | tf.nn.max_pool3d | uncertain | preserved | final |
| fixed805 | mirrorfuzz | tfpt-6c592cb80377487d | tf.rank | changed | changed | final, first |
| fixed805 | mirrorfuzz | tfpt-f88b07ec0536fb44 | tf.rank | changed | changed | final, first |
| fixed805 | mirrorfuzz | tfpt-684e59dbb6759203 | tf.rank | changed | changed | final, first |
| fixed805 | mirrorfuzz | tfpt-760465201a80940f | tf.rank | changed | changed | final, first |
| fixed805 | mirrorfuzz | tfpt-b544091ab2613db2 | tf.rank | changed | changed | final, first |
| fixed805 | gandalf | tfpt-5c7248a8312ef841 | tf.reshape | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-049f586e84f00254 | tf.shape | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-4b9221385cb6d38f | tf.shape | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-055f12f787b2fd7e | tf.shape | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-25cfece4f0e933b6 | tf.shape | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-50bbad4984b6541b | tf.shape | uncertain | preserved | final |
| fixed805 | dllens | tfpt-2d6417e973878d2a | tf.size | changed | preserved | final |
| fixed805 | dllens | tfpt-c897b81f30d81f13 | tf.size | changed | preserved | final, first |
| fixed805 | mirrorfuzz | tfpt-2d6417e973878d2a | tf.size | changed | preserved | final |
| fixed805 | mirrorfuzz | tfpt-aaeb8daf616e7373 | tf.size | changed | preserved | final, first |
| fixed805 | dllens | tfpt-aaeb8daf616e7373 | tf.size | changed | preserved | final, first |
| fixed805 | dllens | tfpt-5c3d5f7184498705 | tf.size | changed | preserved | final |
| fixed805 | gandalf | tfpt-a3ab40cba9778e64 | tf.slice | uncertain | preserved | final |
| fixed805 | gandalf | tfpt-79756b20bf40a9f6 | tf.slice | uncertain | preserved | final |
| fixed805 | dllens | tfpt-bc47072ac50da3a4 | tf.split | uncertain | preserved | final |
| fixed805 | dllens | tfpt-a958311991ff00f3 | tf.split | uncertain | preserved | final, first |
| fixed805 | dllens | tfpt-df30e0f049aa7087 | tf.split | uncertain | preserved | final |
| fixed805 | dllens | tfpt-752c76848a203e38 | tf.split | uncertain | preserved | final |
| fixed805 | mirrorfuzz | tfpt-a958311991ff00f3 | tf.split | uncertain | preserved | final, first |
| fixed805 | dllens | tfpt-da3fbf384a963570 | tf.unstack | uncertain | preserved | final |

[协议与代码依据](REVIEW_PROTOCOL.md) · [逐例理由及变化](changes.json) · [审查 A](reviewer_A.jsonl) · [审查 B](reviewer_B.jsonl) · [审核完整性](review_progress.json)

原审核仍在 fixed700/fixed805 的 intent_reviews 及原证据包中。新候选 manifest 固定其材料哈希；evidence_sha256.json 固定本轮引用文件。publication intent_review.json 内 previous_review 保留被覆盖判断。两位 agent 属于同模型体系，路径可见方法，裁决者参与实现；不宣称人工金标准或严格盲审。

重建：`python -m baselines.output_policy_review --apply`，然后运行两个 fixed*_report（不传 --method）及 directional_report。原 fixed*_review_finalize 的 --apply 已转到当前有效审核入口，原 collect 仍可读取原版本。
