# 输出口径澄清：2026-12-09 独立复审

用户要求按 CRAFT 输出口径统一 P，并复审双方向 Gandalf。此文件在本轮独立复审前冻结；是本地评估协议的显式修订，不是声称重新发现了历史人工审核规则。原生成程序、输入、执行记录、原审核和原档案不改写。历史 CRAFT P 保留历史来源，未据此全量重审，不能声称六种方法的审核质量/预算完全一致。

依据的仓库版本为 81ade9e957e85855bf7046109bf2f5e3bc9e26a6。`tf_pt_test/llm_enhanced_compare.py:415-460`、`pt_tf_test/llm_enhanced_compare.py:533-571` 将 Tensor、ndarray、普通输出转换为 NumPy 后检查形状/值，不要求框架对象类一致。`experiments/code/shared/numeric_oracle.py:8-35` 按有序 list/tuple 叶子保存观测值，不要求这两种序列的 Python 类一致。`experiments/code/shared/intent.py` 的 P 判据仍然是六维语义审核，不是 allclose。以下为据此明确的统一解释；特别是 Gandalf 的 source-layout 边界属于此次本地协议澄清，不是官方 Gandalf 行为或已证明的历史 CRAFT 标签口径。

审核单位是冻结测试表达的前向计算。按以下规则检查实际已执行完整管线的输出：

1. 允许不改变值/shape/dtype 的 Tensor→ndarray 观测转换。Gandalf worker 在原实验中实际执行、已保存且可核验的逆布局转换属于本地迁移适配的最终观测输出；同时保留官方层的 raw 输出。TF→PT 使用 `target_in_source_layout` / `target_outputs.npz`；PT→TF 使用 `source_layout_outputs.npz`。必须逐例核对真实转换轴、输入布局和输出内容，不能事后猜排列让 allclose 通过，也不能使用原来未执行的修复。
2. 多输出允许 list/tuple 包装互换，但叶子数、嵌套关系、顺序、每叶 shape/dtype/值必须保持，且源无容器类型/可变性断言。不能用此规则把单 Tensor 包成一项 list、随意 flatten、stack、拆掉必要轴或忽略丢失输出。
3. 对只查询形状/维数/元素数的元数据操作（shape、rank、size/numel、broadcast_shapes），允许原生整数/Size 序列与默认整数 Tensor 表示同一标量/有序维数；必须来自真实冻结输入元数据或原生形状运算，值精确、无溢出/丢维。序列化 Python int 的 int64 不是实际 Tensor cast。显式 out_type/dtype、类型断言、后续 dtype 相关运算必须保留；本规则不放宽一般数值 Tensor 的 dtype、argmin/索引输出 dtype 或实际计算精度，也不允许用冻结输出常量代替运算。
4. 保留原六项：core_operation、tensor_data_and_structure、parameters、boundary_condition、property_assertions、no_bypass。仅数值一致、S=1、相同 shape 均不足以判 P。缺陷已明确为 changed，必要证据不足为 uncertain。源代码优先于描述文字；不补未存在的断言。

两个独立 agent 各读同一材料和本协议，不能读对方记录或统一成绩。每例须读完整源和目标/绑定；Gandalf 还须查完整 worker 和原生算子；核验材料哈希并提供逐例依据。preserved 的六项只能 pass/not_applicable，core_operation/no_bypass 必须 pass；changed 至少一项 fail；uncertain 不计 P。

输出 JSONL 字段与 shared.intent.validate_review 一致：review_id、reviewer（reviewer_A/B）、reviewer_kind=independent_agent、label、checklist、rationale、evidence_paths。增加 output_policy_id=craft_observable_output_v2_20261209，理由中明确原生核心、布局或表示、参数/dtype/边界、无旁路的具体证据。可以指出选入候选却不适用新规则的程序，不能预设应通过。两位 agent 同模型体系，路径未盲化；父 agent 参与适配实现并负责裁决。不是人工金标准。

候选范围：Gandalf 双方向所有 uncertain；三项方法中此前未 preserved 且源 API 为上述元数据操作的程序；此前 uncertain 且原因涉及 list/tuple/容器的程序。并扫描全部非 preserved 判断，记录不受表示规则影响的核心/参数/dtype/结构错误。首轮/最终相同程序复用判断；不同程序分别保留。此选择按输出问题而非方法名给额外豁免。
