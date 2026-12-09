# 跨方法适用范围检查

筛查两个原审核快照中全部 760 份非 preserved 程序的既有理由和六维标签，形成 screening.json；这不等同重新审核全部程序。选入 50 份：Gandalf 的 32 份 uncertain、其他方法的 18 份元数据或 list/tuple 边界候选。候选清单在两位独立 agent 开始复审前固定。判断结果不由筛查标签推算。

未选入的 710 份保留原判断。实际 dtype/计算精度变化，argmin/top-k 索引 dtype，丢失多输出，单 Tensor 与序列间增减层级，稀疏结果未恢复稠密表示，以及只改输入布局而没有真正执行输出逆置换，均不属于此次允许的表示转换。out= 副作用、未初始化存储、病态数值算法等问题也没有在本次输出协议中解决，保持原 uncertain/changed。已有 preserved 不由这项允许表示等价的澄清撤销。

例：MirrorFuzz 的 TF max_pool3d 等程序仅返回 NCDHW，未执行返回 NDHWC 的步骤，不能因 Gandalf worker 曾实际执行逆置换而一并通过。TF where 返回按轴分拆的 tuple 与源坐标矩阵的 rank/叶结构不同，不属于 list/tuple 包装互换。Gandalf TF top_k 的真实 int64 索引不同于源 int32，仍为 changed，不能按 shape 元数据例外放行。

本轮以逐例源程序和已执行程序为证据，未重新生成或修复任何目标；历史 CRAFT P 未重审，不能把此次统一表示规则写成跨方法标签质量已经完全一致。
