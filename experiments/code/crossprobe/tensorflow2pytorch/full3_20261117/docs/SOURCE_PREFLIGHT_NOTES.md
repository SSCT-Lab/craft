# 首批源端预检的排除项复核

本说明只读复核首批 50 个新源用例，加上原样复用的 12 个 pilot，用例处置快照共 62 个：46 个 `eligible`，11 个 `source_failed`，3 个 `expected_source_error`，2 个 `fixture_error`。这里的 16 个排除项都发生在公共源端准备阶段；不能记为 CRAFT、CrossProbe 或匹配器的迁移失败。本轮复核时，匹配与迁移尚未开始。

完整原始语料仍是 210 个源 API、1,053 个结构化种子。62 是当前快照的已处置数，46 是当前快照可正常执行的源用例数，均不能当作最终全量分母。后续必须同时报告 1,053 个种子的全部处置、最终源端 eligible 数，以及各类排除数量。

## 三类根因

| 类别 | 数量 | API 与观察到的原因 | 能得出的结论 |
|---|---:|---|---|
| 种子与运行时/公共 API 不兼容 | 10 | `tf.batch_to_space` 的 5 个调用仍传 `block_size`；当前 TensorFlow 调用要求 `block_shape`。`tf.cond_v2` 的 5 个调用报公共模块无此属性。 | 当前冻结程序在锁定运行时不能运行；不能据此断言对应数学功能不能实现。 |
| 物化得到的值违反源 API 约束 | 4 | `tf.dynamic_partition` 的分区编号超出 `[0, num_partitions)`。 | 当前冻结输入非法；这不是目标框架迁移失败，也不能概括为原始测试意图本身非法。 |
| 公共源用例物化/导出尚未支持 | 2 | `tf.dynamic_stitch` 的不同长度索引列表被尝试整体转换为一个 NumPy 数组，导出前抛异构形状错误。 | 源端处理器存在工程缺口，尚不能确定这些用例的正常执行资格；不能归因于 TensorFlow 或任一迁移方法。 |

原始状态字段保持冻结。上表是解释根因的附加审查，不重写 `source_failed`、`expected_source_error`、`fixture_error`，也不改变公共分母筛选规则。

## batch_to_space：参数兼容错误掩盖了原测试条件

以下 5 个源程序均在进入运算前报 `TypeError: Got an unexpected keyword argument 'block_size'`：

| case_id | seed_index | 当前状态 | 原描述的用途 |
|---|---:|---|---|
| `tfpt-e9ee5b10421eb900` | 0 | source_failed | 正常 float32、block_size=2、零裁剪 |
| `tfpt-3b5bcee98f5d5b68` | 1 | source_failed | 正常 bfloat16、block_size=2、零裁剪 |
| `tfpt-c6a91b2fb9f45880` | 2 | expected_source_error | 描述为输入维度不足的错误处理 |
| `tfpt-5d12bd09b69fd133` | 3 | expected_source_error | 描述为 block_size=0 的错误处理 |
| `tfpt-ad97533e7078be2a` | 4 | expected_source_error | 描述为 block_size=1 非法的错误处理 |

后三项的 `expected_source_error` 来自原描述中的错误测试标记。实际报错都是参数名不兼容，**没有证明原描述希望覆盖的维度/block 边界已被触发**。尤其不能从此把 block_size=1 宣称为当前 TensorFlow 的非法值。

两个正常用例还存在描述与物化数据不一致：声称“零裁剪”，但保存的 `source.npz/input_1` 分别是 `[[0,7],[4,7]]` 和 `[[9,1],[7,0]]`，不是全零。第二个用例展开后的第一个空间维度为 10，裁剪和也为 10；即使另行修复参数名，也不能直接当作原本声明的零裁剪测试。是否恢复、如何恢复，需要另立源输入版本并重新预检，不能在当前冻结用例上悄悄替换。

证据：各用例目录中的 `source.py`、`source_stderr.txt` 和 `source.npz`；例如 [正常 float32 源码](../data/c/tfpt-e9ee5b10421eb900/source.py)、[对应错误日志](../data/c/tfpt-e9ee5b10421eb900/source_stderr.txt)。API 参数的语义依据为 [TensorFlow batch_to_space 官方文档](https://www.tensorflow.org/api_docs/python/tf/batch_to_space)。

## cond_v2：公共符号与结构化表示均有限制

5 项分别为 `tfpt-867c1b3e4de8eb16`、`tfpt-ce4a7b3ee28fbc46`、`tfpt-81671d2bb5a6d588`、`tfpt-d7d22fb0960c9a05`、`tfpt-8c3652f11504e544`，均报 `AttributeError: module 'tensorflow' has no attribute 'cond_v2'`。

这说明当前公开运行时不能按原符号调用。不能只替换为 `tf.cond` 就宣称恢复了全部测试：前两项的分支函数在结构化种子中保存为字符串，导出程序仍传字符串；后三项的描述涉及嵌套分支、梯度或 `tf.function`，而生成的源程序只是一次函数调用，未表达完整的控制流/梯度测试。应把这部分记录为种子表示与公共运行时的兼容/表达限制。

证据：[首项源程序](../data/c/tfpt-867c1b3e4de8eb16/source.py)、[嵌套描述对应的源程序](../data/c/tfpt-81671d2bb5a6d588/source.py)，以及各自的 `source_stderr.txt`。

## dynamic_partition：默认随机值不满足分区编号约束

`num_partitions=4` 要求分区 ID 位于 `[0,4)`。实际冻结的 `source.npz/input_1` 为：

| case_id | 实际 partitions | 首个报告错误 |
|---|---|---|
| `tfpt-70e29ba1c01f07be` | `[4,2,4,9,7,6]` | partitions[0]=4 |
| `tfpt-23c383ab70a9fc7d` | `[8,8,1,8,9,7]` | partitions[0]=8 |
| `tfpt-683d3fe176115b18` | `[4,4,9,5,3,6]` | partitions[0]=4 |
| `tfpt-aa5060d9e9034a7a` | `[0,6,0,0]` | partitions[1]=6 |

原描述分别是正常 1D float32、1D bfloat16、2D 数据及空分区测试；描述未要求非法 ID。种子只保存 shape/dtype，原生默认整数生成器生成了不满足本 API 约束的值。原生 `_bounded_index_array` 没有处理 `partitions` 字段，因此不能把这 4 项说成测试作者有意构造的错误输入，更不能把它们计入目标迁移失败。

证据：四个用例的 `source.npz` 和 `source_stderr.txt`；规则参见 [TensorFlow dynamic_partition 官方文档](https://www.tensorflow.org/api_docs/python/tf/dynamic_partition)。当前数据未截断、取模或重新采样。

## dynamic_stitch：需另行修复的系统性导出缺口

`tfpt-cbf72989e7c79a3d` 的索引列表长度是 `[3,5]`，数据列表长度对应 `[3,5]`；`tfpt-c5c9e663d32e15ad` 的索引列表长度是 `[3,2,3]`，数据的首维对应 `[3,2,3]`。这些列表允许各输入拥有不同长度，不能为了导出而强行堆叠为一个矩形数组。

两项已生成 `frozen_case.json` 和 `frozen_inputs.npz`，但未成功生成 `source.py`、也未执行 TensorFlow。错误来自原生 `prepare_arguments.convert_value` 对 `indices` 列表的通用处理：元素已经是 ndarray 时，它们不再满足“元素为 dict”的条件，于是走 `np.array(value)`；不等长数组无法堆叠，得到 `inhomogeneous shape`。这是可重复、与具体目标方法无关的源程序导出缺口。

此缺口应在后续独立源处理器版本中按 API 语义保留列表层级，再对这些冻结数组做源执行预检。即使导出修复，也还需要实际执行才能判断完整输入是否正常；本说明不预先把它们改判 eligible。本轮未修处理器、未重物化、未更改旧快照或新 full3 用例。

证据：两项目录中的 `case.json`、`frozen_case.json`、`frozen_inputs.npz`，以及原生 [llm_enhanced_compare.py](D:/graduate/DFrameworkTest/tf_pt_test/llm_enhanced_compare.py) 的 `prepare_arguments` 列表转换分支。API 列表语义参见 [TensorFlow dynamic_stitch 官方文档](https://www.tensorflow.org/api_docs/python/tf/dynamic_stitch)。

## 结果解释与后续版本边界

当前共同 normal-execution 协议可继续保留全部 1,053 项处置并从源端 eligible 集合构造同一迁移分母，但其覆盖范围受上述语料与源处理器限制。最终报告应单列 `fixture_error`，明确它表示未完成源程序构造的工程缺口，而不是证实源测试语义非法。

如果后续补参数别名、约束随机输入或修复列表导出，应使用新的源准备版本，保存与当前版本的差异，并让所有方法共用新版本的输入与分母；当前已冻结的 case、日志及 pilot 不应被覆盖。方法执行前的排除策略不能根据目标方法的结果再调整。
