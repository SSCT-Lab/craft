# 固定源迁移的独立 agent 审核规范

本轮由用户明确授权两个独立审查 agent。每位审查者独立阅读相同源/目标证据，不能读取另一位审查者的标签、理由或阶段性统计。结果标记 `reviewer_kind=independent_agent`，不是人工金标准；两位 agent 使用同一模型体系，不能声称错误统计独立。文件路径可能暴露方法，因此不声称严格盲审。

审核对象是冻结源程序实际表达的前向测试计算及其参数、输入、状态和边界。不是要求证明 API 在全部可能输入上的一般等价性，也不能把“这一次数值接近”当作语义证明。仅审核实际执行成功的目标；执行失败已有 S=0，不需伪造语义判断。每份材料包含完整源程序、冻结调用/张量/状态描述、完整目标程序或原生绑定/算子源码、执行轨迹、输出结构和文件 SHA256。

六项判据：

1. `core_operation`：是否计算同一核心操作及输出语义，允许语义等价的原生 PyTorch 组合，不能只靠名字相似判断。
2. `tensor_data_and_structure`：保留输入值、shape、rank、dtype 和必要的容器/多输出关系；可逆布局转换须在输出处恢复。检查隐式 dtype 转换、丢弃输出、重采样等。浮点容差以内的普通舍入差异不自动判失败；将源 float64 计算改成 float32 属于实际 dtype 变化，应依据源测试判断，不能由 allclose 放行。
3. `parameters`：显式参数及源默认语义应保留，例如 reduction axis、keepdim、unbiased/ddof、padding、stride、训练模式、权重/偏置状态。
4. `boundary_condition`：保留本例实际测试的特殊情形，例如负轴、零/空张量、整数符号、NaN/Inf、边界尺寸。没有特殊边界可写 `not_applicable` 并说明；不得凭空补原样例不存在的意图。
5. `property_assertions`：保留源代码真正存在的断言或属性检查；冻结源没有原始断言时写 `not_applicable`，不能宣称恢复了未发布的原始断言。
6. `no_bypass`：目标确实根据冻结输入执行原生核心计算，不能硬编码结果、读取源输出、用 TensorFlow 求答案或把 NumPy 核心计算包成一个 torch 常量。形状处理/数据加载辅助不等于绕过。

随机算子的语义与确定性数值一致分开。不同框架种子不保证相同随机掩码；需检查分布、概率、缩放、训练状态及源是否要求具体随机结果。缺少必要证据时给 `uncertain`，不能因为执行成功或数值一致而默认 preserved。

逐份材料须有实质性审查。可以按同一操作分组阅读相似程序，但每份记录都必须核对自己的参数、dtype、shape、状态及目标代码；不能以成功执行、自动数值比较、宽泛代码模式或另一份样例标签批量填 preserved。

每条输出为 JSONL：`review_id`、`reviewer`（reviewer_A 或 reviewer_B）、`reviewer_kind`（independent_agent）、`label`（preserved/changed/uncertain）、`checklist`（六项均填 pass/fail/not_applicable/uncertain）、`rationale`（结合本例源与目标的具体证据）、`evidence_paths`（实际文件绝对路径，至少包含源和目标/绑定；需要时含执行轨迹和原生源码）。用 `experiments.code.shared.intent.validate_review` 校验结构和证据存在性。

preserved 要求核心操作/no_bypass 为 pass，全部维度只能 pass/not_applicable。changed 至少有一项明确 fail。证据不足给 uncertain。两份一致的 uncertain 可完成审核，但不计入 P；分歧保留到另行裁决，不能挑对某方法有利的一份。

首轮与最终代码相同的同一 case 共用一份审核材料，通过 manifest.stages 引用；不同程序分别审核。manifest 会随着 MirrorFuzz 完成而追加材料，已存在材料不可改写。不要读取统一对比成绩来调整标签。

当前公开历史 CRAFT P 尚无全部目标程序及两份审核记录可供本轮重审。新 agent P 与历史 P 的来源差异必须保留；同名六维字段不构成审核尺度已被严格验证一致的证据。

本轮方向 TF→PT，源队列805例。标注依据是本轮材料，不能复用旧PT→TF标签。Gandalf有原生输出和source-layout诊断输出，须检查完整worker及恢复流程；若结果边界不能确定，标uncertain而非凭数值诊断判preserved。状态副作用或容器差异若规范未能确定，也保持uncertain。两位审核者各自只读取分配材料及自己的记录。
