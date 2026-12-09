# Gandalf 17 例 uncertain 复核

历史记录：本报告按旧输出边界保留 17 例 uncertain，依据为 Git 提交 `81ade9e`。后续用户要求统一输出口径后的有效标签见[版本化独立复审](../../output_policy_20261209/README.md)，不再以本历史结论作为当前 P。
2026-12-09 逐例重新阅读冻结源程序、绑定参数、官方算子、适配 worker、输出归档和原两份审核。**17 例全部只有 attempt_0001，原生重试 0，LLM 调用 0。它们不是重复请求，也没有重复计入分母。** 原两位 agent 均标 uncertain；本次由参与实现的父 agent 复核，不冒称第三份独立盲审。

结论是核心计算一致的证据充分，但原规范的输出边界定义仍有缺口，保留 17 个 uncertain，不加到 P，也不把它们改称已证明 changed。Gandalf 仍为 N=805、S=184、P=152、changed=15、uncertain=17。

## 意图保持怎样判定

审查对象是冻结源程序实际表达的计算，不仅是 API 名称、文字描述或某次输出 allclose。先要求目标确实执行成功，再独立核对六项：

1. 核心操作与输出语义相同，允许等价的原生算子组合。
2. 输入值、shape、rank、dtype、布局及必要多输出关系保持。
3. 显式参数和实际默认语义保持，如 axis、stride、padding、keepdim、权重状态。
4. 保留该例真实包含的边界，如空批、负轴、零维；不凭文字描述补造未执行条件。
5. 保留源程序真正存在的属性断言；这 17 例没有断言，标 not_applicable。
6. 核心计算不能由硬编码、源框架、读取参考输出或 NumPy 旁路代替；形状处理和输入加载辅助不自动算旁路。

preserved 要求核心操作与 no_bypass 为 pass，其他项均 pass/not_applicable；任一明确 fail 才判 changed；缺证据或规范未决定的边界判 uncertain。原流程需两位独立判断，一致后采用，分歧另行裁决。结构校验脚本只能检查字段、证据和汇总，不能自动证明语义。

## 17 例的具体问题

**12 例布局边界**：9 个池化、1 个空张量 reshape、2 个 slice。原生 Torch 计算及窗口/切片参数正确。worker 确实在执行后通过 NumPy 逆转置另存 source-layout 输出，逐例验证与所存诊断完全一致，并满足源 shape/dtype 及原数值容差；不能说“完全没有恢复布局”。但执行记录同时把原生 Tensor 存为 target_output，把恢复后的 ndarray 存为 target_in_source_layout，协议没有明确后者就是被评估的返回边界。数值诊断正确不能消除这个定义缺口。

例如 tfpt-d58ab744feaac2a8 的源输出为 [1,2,2,1]，Torch 原生输出为 [1,1,2,2]，另存的逆转置结果为 [1,2,2,1]。还需统一规定输出适配是否属于目标程序，以及最终返回何种类型。tfpt-79756b20bf40a9f6 的 raw 和源 shape 都是 [4,4,4,4]，但轴上元素顺序不同，不能只检查 shape。

**5 例 shape 返回类型**：源 tf.shape 实际返回默认 int32 Tensor，官方 Shape.forward 直接返回 x.shape，即 torch.Size。五例提取的维度值均正确，读取真实输入的形状不算计算旁路；但目标没有把结果变成 int32 Tensor。归档里 int64 是 Python 整数序列化的 dtype，不能误称真实 int64 Tensor。规范尚未决定这种元信息容器替换是否允许。

其中 tfpt-049f586e84f00254 的描述写“int64输出”，实际冻结代码没有 out_type 参数；tfpt-50bbad4984b6541b 的描述写“稀疏张量”，实际代码没有构造稀疏张量。本次按实际代码审核，未把描述差异归为 Gandalf 失败。

| 用例 | 源操作 | 核查要点 | 问题类别 |
| --- | --- | --- | --- |
| tfpt-4969877b55487f13 | tf.nn.avg_pool | 空批[0,4,4,1]，2×2/stride2 SAME实际无补边；空批池化保持，raw通道轴在第二维。 | 布局边界 |
| tfpt-b7687c02bc52ec41 | tf.nn.avg_pool | float64[1,4,4,2]，2×2/stride1 VALID，每窗四项均值及双精度保持；raw为NCHW。 | 布局边界 |
| tfpt-d58ab744feaac2a8 | tf.nn.avg_pool | float32[1,4,4,1]，2×2/stride2 VALID，四个非重叠窗口保持；raw [1,1,2,2]不同于源[1,2,2,1]。 | 布局边界 |
| tfpt-9ff2948d5e2f8cf5 | tf.nn.avg_pool3d | float32[1,3,3,3,1]，单位核/stride2 SAME无需补边，各空间轴取0、2位置；raw为NCDHW。 | 布局边界 |
| tfpt-0232c654f66b53c1 | tf.nn.avg_pool3d | float32[1,3,3,3,3]，2³/stride2 VALID，每通道首个八元素窗口平均保持；raw为NCDHW。 | 布局边界 |
| tfpt-0a2b870708e303c2 | tf.nn.avg_pool3d | float32[1,7,7,7,1]，2³/stride3 VALID，空间起点0、3的八元素窗口保持；raw为NCDHW。 | 布局边界 |
| tfpt-0df65dcdae57df05 | tf.nn.max_pool | 空批[0,8,8,8]，3×3/stride2 SAME；原生补零但本例没有非空负值窗口，不虚构补零反例；raw为空NCHW。 | 布局边界 |
| tfpt-1fd967ece6095214 | tf.nn.max_pool3d | float32[1,3,3,3,3]，2³/stride2 VALID，每通道首个八元素窗口最大值保持；raw为NCDHW。 | 布局边界 |
| tfpt-0adbb190407ac937 | tf.nn.max_pool3d | 空批[0,112,112,112,64]，2³/stride2 VALID，三空间轴减半与空批保持；raw通道轴顺序不同。 | 布局边界 |
| tfpt-5c7248a8312ef841 | tf.reshape | 空float32[0,6]到[0,2,3]，原生reshape(-1,2,3)推断0正确，decoder又换成raw [0,3,2]。 | 布局边界 |
| tfpt-049f586e84f00254 | tf.shape | bool[1,2,1,3]取形状，轴值和单例维保持；描述写int64，但实际冻结源未传out_type，默认int32，不能按描述虚构参数。 | Size/Tensor 类型边界 |
| tfpt-4b9221385cb6d38f | tf.shape | float64[2,3,4]取形状，真实输入的全部维度正确；源返回int32 Tensor，目标返回torch.Size。 | Size/Tensor 类型边界 |
| tfpt-055f12f787b2fd7e | tf.shape | float32[2,3]取形状，真实输入轴值[2,3]保持；无构造int32 Tensor的目标步骤。 | Size/Tensor 类型边界 |
| tfpt-25cfece4f0e933b6 | tf.shape | int32[5]取形状，数据中的零不影响维度提取；目标Size([5])不等于已证明满足源Tensor类型边界。 | Size/Tensor 类型边界 |
| tfpt-50bbad4984b6541b | tf.shape | 冻结源为普通float32[3,4]张量的tf.shape，未构造稀疏张量；目标正确提取[3,4]，但返回容器不同。 | Size/Tensor 类型边界 |
| tfpt-a3ab40cba9778e64 | tf.slice | float32[4,10,10,4]，transport和encoder抵消后切片[:,5:6,2:5,:]正确；decoder输出raw [4,4,1,3]。 | 布局边界 |
| tfpt-79756b20bf40a9f6 | tf.slice | float32[4,4,4,4]全选切片，size=-1按剩余长度4绑定正确；raw虽同shape，decoder仍改变非空数据的轴顺序。 | 布局边界 |

若后续统一明确“完成可逆布局适配后的输出”为评估边界，可重新审核这 12 例；5 个形状查询还需统一元信息容器和 dtype 规则。规则必须对 CRAFT 与全部 baseline 一致，不能为提高某项 P 临时放宽。原规范、审核标签、原始执行和归档本轮均未改写；没有新增目标重跑或 LLM 请求。

[逐例事实、输出校验和证据哈希](audit.json) · [原审核规范](../intent_reviews/REVIEW_PROTOCOL.md) · [原逐程序双审](../../../../experiments/craft_vs_gandalf/tensorflow2pytorch/migration_results/intent_review.json)

作者环境可使用带 NumPy 的执行解释器运行 `python -m baselines.gandalf_uncertain_audit`。该脚本验证已保存材料、单次执行及输出结构，不自动生成 P。
