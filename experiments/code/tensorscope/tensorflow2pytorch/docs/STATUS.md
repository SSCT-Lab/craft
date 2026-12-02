# 当前实验状态

日期：2026-11-18。状态：**TensorScope全量迁移执行与意图审核均已完成，CRAFT未重跑。** [全量最终报告](../results/full_tensorscope_v1_20261117/FULL_REPORT.md)及[三指标机器汇总](../results/full_tensorscope_v1_20261117/summary.json)为当前结果。审核范围、外发授权与记录见[全量意图审核](FULL_INTENT_REVIEW.md)。

## TensorScope全量最终结果

原始1053条全部有处置记录，按当前源端资格规则N=805；另248条源端排除单列。

| 方法 | 成功迁移数S | 成功率S/N | Qwen辅助确认的意图保持数P |
|---|---:|---:|---:|
| TensorScope固定种子迁移适配 | 375 | 46.58% | 343 |

2026-11-18 13:34（北京时间）完成新增365条审核：333条preserved、32条changed、uncertain=0；复用小批量10条已确认preserved，共P=343，待审=0。A/B初审730份，23条分歧由C仅看原始证据独立核验。该流程为同一Qwen Plus快照的独立上下文辅助判断，非独立人类双审；程序完整性校验不等于每条语义判断的人工真值。

最终校验确认1053条原执行检查点和证据未变，365份审核包/原始响应与固定提示一致，A/B/C规则、8批审核检查点、token账本和最终计数一致。初版网络限流后仅修订调用调度，保留已完成108条，不改模型请求正文；9项修订检查通过。所有请求793次，已知tokens为27,670,529，36次无返回usage的尝试单列。

[1053条联合索引](../results/full_tensorscope_v1_20261117/case_index.reviewed.csv)包含最终审核标签；原`case_index.csv`保留为审前执行快照，取当前P时不要使用其旧审核字段。后续全量CRAFT比较仍需取得其他项目的映射补齐版记录并核对共同源输入和分母。

## 小批量最终结果

共同N=12，最终有效运行`pilot_v2_20261117`。

| 方法 | 可执行迁移数量S | 可执行迁移成功率 | 保留核心测试意图数量P |
|---|---:|---:|---:|
| CRAFT：映射补齐版（只读复用） | 12 | 100% | 11 |
| TensorScope固定种子迁移适配 | 10 | 83.33% | 10 |

按用户指定，当前CRAFT对照已切换为映射补齐版（craft_completed_map，p1）。旧对照保留为历史记录；两个方法均未因本次参照切换而重新执行。TensorScope的P由Qwen Plus同一模型的两个独立无历史上下文辅助核验，10条标签一致，无待审或分歧；不是人工审查，模型偏差可能相关。CRAFT沿用原有审核，审查者来源不同。六项标准一致，具体限制见报告。

## 代码修正与验收

首轮pilot_v1发现补齐代码的TF OpDef可变参数端口编号错误，误将concat浮点输入当axis整数参数。该轮整体作废并保留诊断。修复后39项合成/组件测试全部通过，无跳过；按原12条完整重新运行TensorScope为V2，不选择性合并两轮结果。

V2工程校验确认12条唯一任务、48份源工件及执行时原始CRAFT导入指纹一致；当前映射补齐参照另有独立来源校验；目标有实际ATen执行、60秒时限和完整代码/图证据。10条数值诊断均一致，但数值一致不决定S/P。两项失败是所用转换器的动态Conv权重和Bitcast支持限制。

TensorScope方法自身模型调用为0；Qwen请求仅用于独立意图辅助核验，费用/usage单列。密钥未保存。原始迁移与额外生成后代分开，后代未混入S/P。

## 范围边界

本实现为按论文补齐的受限固定种子迁移适配，框架实现谓词抽取覆盖边界已在补齐说明明确；不声称作者历史完整工具或六框架全量精确复现。N=12结果不外推到原始1053条。

用户已授权TensorScope独立全量，`configs/authorization.json`的full授权已开启。其他项目负责CRAFT全量，不作为TensorScope启动前提；后续成对汇总仍须核对共同源端有效集合及实际输入，不能把CRAFT历史缺失记成方法失败。

## 全量执行与断点

2026-11-18 03:29（北京时间）完成21/21批，1053条原始任务均有唯一完成检查点：12条小批量直接复用，新增处理1041条。按当前源端资格规则，N=805，S=375，成功率46.58%；另248条源端排除（source_failed 199、expected_source_error 14、fixture_error 35），准备待复核为0。当时意图审核尚未启动；现已完成，见上方全量结果。

2026-11-18 08:24（北京时间）执行完成校验通过：全体原始case_id与检查点集合一致，所有检查点证据指纹、方法/控制器/运行环境/源准备快照和21批完成记录指纹均通过，计数从1053条检查点重新计算。校验记录见[execution_verification.json](../results/full_tensorscope_v1_20261117/execution_verification.json)。13:34意图审核也已完成；全量两方法比较仍需取得CRAFT记录并核对共同输入。

运行名`full_tensorscope_v1_20261117`，原始集合1053条、210个TF API。全部12条小批量终态（成功与失败）及意图审核直接复用；剩余1041条分21批，通常每批50条、末批41条。新用例串行执行，每条原子checkpoint，约10秒刷新心跳，每批保存完成报告。

2026-11-17 18:15（北京时间）恢复时已保留27条完成记录，其中复用12条、新处理15条。归档控制器修正了约束拒绝时尚无成功路径ONNX指纹的边界检查；方法代码与执行规格未变，8项恢复/归档回归检查通过，27条完成项的文件指纹未变。原版和修订版控制器、修订原因及测试证据保存在运行目录的`implementation_snapshot/`和`controller_revision_v2.json`。

源端无效或预期异常单列，不与TensorScope方法失败混记。审核过程中新增标签先为pending、最终P未就绪时为null；当前均有终态且P=343。迁移执行本身不调用大模型，Qwen请求只用于独立意图辅助审核，单独记账。

恢复、停止、逐条证据位置见[全量说明](FULL_RUN.md)。重启时验证所有完成项并跳过，未完成当条保留旧尝试后续跑，不从头执行。

## 结果与复核入口

- [全量最终报告](../results/full_tensorscope_v1_20261117/FULL_REPORT.md)、[全量机器汇总](../results/full_tensorscope_v1_20261117/summary.json)、[最终审核校验](../results/full_tensorscope_v1_20261117/intent_review/final_verification.json)
- [全量意图审核明细](../results/full_tensorscope_v1_20261117/audits_finalized.json)、[改变/不确定理由](../results/full_tensorscope_v1_20261117/intent_review/nonpreserved_or_uncertain_cases.json)
- [全量实时进度](../results/full_tensorscope_v1_20261117/PROGRESS.md)、[逐条索引](../results/full_tensorscope_v1_20261117/case_index.csv)、[事件日志](../results/full_tensorscope_v1_20261117/events.jsonl)
- [全量协议](../configs/full_tensorscope_protocol.json)、[断点恢复说明](FULL_RUN.md)、[控制器修订与回归证据](../results/full_tensorscope_v1_20261117/controller_revision_v2.json)
- [小批量报告](../results/pilot_v2_20261117/PILOT_REPORT.md)
- [三指标机器汇总](../results/pilot_v2_20261117/summary.json)
- [逐条结果CSV](../results/pilot_v2_20261117/per_case_metrics.csv)
- [工程证据校验](../results/pilot_v2_20261117/engineering_verification.json)
- [意图核验及证据](../results/pilot_v2_20261117/audits_finalized.json)
- [Qwen审查协议](PILOT_INTENT_REVIEW_PROTOCOL.md)
- [39项验收日志](../results/verification/unittest.log)
- [首轮作废原因](../results/pilot_v1_20261117/invalidation.json)
- [实验方案](EXPERIMENT_PLAN.md)、[补齐边界](TENSORSCOPE_RECONSTRUCTION.md)、[CRAFT复用](CRAFT_REUSE.md)
