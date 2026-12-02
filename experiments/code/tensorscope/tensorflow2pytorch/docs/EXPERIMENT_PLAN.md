# CRAFT 与 TensorScope 的 TensorFlow→PyTorch 测试迁移对比方案

日期：2026-11-17。方案准备和已授权小批量均已完成，当前CRAFT参照为映射补齐版。用户随后明确授权启动TensorScope独立全量，CRAFT全量由其他项目承担，本项目始终不重跑CRAFT。全量调度、逐条持久化与恢复以[全量补充协议](FULL_RUN.md)为准，动态状态见[STATUS](STATUS.md)。

本次授权区分“独立执行TensorScope”和“发布两方法配对比较”：前者不等待CRAFT全量，后者仍须取得其他项目CRAFT记录并核对输入与共同分母。历史冻结驱动的成对全量门禁保持原样，新独立入口为`tools/full_tensorscope.py`。

## 1. 研究问题及方法名称

在 CRAFT 已有 TensorFlow 测试集合上，比较两种方法产生可执行 PyTorch 测试的能力，以及其中保留源测试核心意图的数量。主指标只有 N、S、S/N、P；不以这些结果推断缺陷发现能力或原论文覆盖率优势。

- **CRAFT 完整方法（既有记录复用）**：只导入并验证已有完整修复与变异流程的结果、输入、目标执行证据和意图审查。
- **TensorScope（论文机制补齐的固定种子迁移适配）**：使用转换器 counterpart、参数数据流、profile/实现约束和错误反馈，将既有源测试构建为目标框架测试。

TensorScope 原论文从约束生成测试，并非以迁移既有测试为主任务。本实验明确改变输入任务，保留其转换器和约束机制。新生成输入属于后代轨道，不能替代原始种子提高迁移指标。不额外给 TensorScope 加入 CRAFT 的目标映射、LLM 修复或专用参数/输出适配。

## 2. 指标与计数规则

一个样本是一个稳定源 case_id 向 PyTorch 的迁移；一个 API 可有多个种子。一个 API 转为多个 ONNX/PyTorch 节点仍只计一个样本。

| 符号 | 定义 |
|---|---|
| N | 当前阶段预先冻结且通过共同源端检查的原始任务数，双方相同 |
| S | 原始任务的首个可执行非后代目标候选数：目标实际执行 PyTorch 运算并正常完成 |
| MSR | S/N×100%；转换完成、生成代码、可匹配 API 数不能替代 S |
| P | S 中按六项标准经双路审核确认保留核心测试意图的数量，0≤P≤S≤N；当前TensorScope使用Qwen Plus两个独立无历史上下文辅助核验，非人工双审 |

语法错误、转换失败、无对应关系、目标执行失败和超时保留为方法未成功，不能从该方法分母删除。source-only 排除在目标方法执行前冻结。原生负向测试和无法物化种子分别归档，不混入当前正常输出轨道。

数值差异不作为 S 或 P 的硬门槛；真实缺陷也可能造成差异。算子实际抛异常属于执行失败，执行成功后的数值比较断言失败单独记录。若对比失败只是源/目标布局、dtype 或默认参数未对齐，应通过意图证据说明，不能以放宽容差认定意图保持。

每任务只选第一个可执行非变异候选。重试、修复及一对多节点不叠加；fuzz 后代另存并标记 parent_case_id，不能替换困难原种子。P 未审查完成时报告“待审”和已确认数量，不将暂态 0 当最终值。

## 3. CRAFT参照版本：用户指定映射补齐版

当前主比较使用 **CRAFT：映射补齐版**。来源为：

`D:/graduate/DFrameworkTest/experiments/craft_vs_crossprobe/tensorflow2pytorch/extensions/matcher_ablation_20261117/results/p1`

方法键为 `craft_completed_map`，既有结果 N=12、S=12、MSR=100%、P=11，无待审。沿用该版本原有执行与审查证据，不重新运行CRAFT，不重新生成意图标签。来源属于既有小批量之后开展的映射补齐扩展，报告中明确标注版本。

数据导入仅做读取、复制与校验：核对12条case_id、源API、种子、描述及四份冻结源工件SHA256，与TensorScope V2所用源数据一致；核验真实目标执行与既有审查，并重新计算三个指标。当前参照选择保存在 `configs/comparison_reference.json`，选定数据位于 `data/craft_mapping_completed/`，证据位于 `inputs/reused_craft_mapping_completed/`。

准备与TensorScope执行当时采用原版CRAFT记录。该不可变原始导入（`data/craft_reuse/`、`inputs/reused_craft/`）继续作为源用例与历史证据保留；原对照报告保存在最终运行的 `comparison_history/original_craft/`。本次仅更换比较参照，不改TensorScope执行协议、输入、代码锁、结果或意图核验。

当前比较复算使用 `tools/recompute_comparison.py` 读取已选参照，再使用 `tools/write_pilot_report.py` 更新报告；执行驱动的历史汇总对应当时原版CRAFT协议。机器可读 `summary.json` 带有明确 `craft_reference`，避免版本混用。

**全量配对记录**：原始集合有210个API、1053条种子，本目录当前CRAFT参照只含12条小批量。其他项目正在运行映射补齐版CRAFT全量，后续只读导入并核对实际源输入与审查口径；不阻止本次TensorScope独立执行，不重跑CRAFT补齐，也不把缺失记录当作方法失败。

## 4. 数据与小批量选择

原始数据快照来自既有 `tf_pt_test/data/tf_test_cases.json`，保存来源 SHA256。`data/all_cases.source_only.jsonl` 保留全部1,053条任务；全量复用小批量12条，新增处理其余1041条。

小批量直接复用主 CRAFT 记录的全部12条 case_id、种子和物化输入，见 `data/pilot_cases.json`、`data/craft_reuse_manifest.json`。这是在 TensorScope 结果未知时固定的既有小批量，不根据 TensorScope 可转换性选择或补位。未映射/转换失败也留在N=12中。

每条复用四份原始工件：`source.py`、`source.npz`、`frozen_case.json`、`frozen_inputs.npz`。归档 Python 中可能含历史绝对路径，保持原字节作为证据；转换器适配层以 AST 提取调用并绑定复制后的 NPZ，禁止直接执行历史脚本、修改旧目录或重新采样。源意图卡复用/重建只读取源端事实，不含 CRAFT 目标映射。

后续全量沿用原始 universe 和原先冻结的资源/源端资格规则，不以 TensorScope 是否支持决定共同分母。全量 source-only 准备和旧 CRAFT 逐条配对完整后，才冻结正式 N。

## 5. TensorScope 必要补齐与主链路

详细论文缺口与上游行号见 [补齐说明](TENSORSCOPE_RECONSTRUCTION.md)。本次补齐不是复制手写演示约束，也不声称恢复作者未公开的完整工件。

1. **冻结源调用→TF 图**：解析源工件的实际 API 调用，按出现位置为张量构建有类型、有形状的图输入；标量/结构参数保持原值。拒绝不支持的动态脚本形式，不静默删参。
2. **TF→ONNX→PyTorch counterpart**：使用实际 tf2onnx 与 onnx2torch 注册表/handler，保存转换规则来源、完整图节点/有序边、输入位置和消费者、FX 图及常量参数。one-to-many 允许，不能使用 CRAFT 目标 API 表。
3. **约束抽取→IR→求解**：从真实 TensorFlow OpDef、ONNX schema、图信息及可获得的 Python 实现谓词建立 type/dtype/rank/shape/value 条件；记录来源与无法解析项。跨参数 dtype、维度和取值条件进入 Z3；计算交集和双向差集，并检查冻结输入。关键条件 UNKNOWN 单独记终态，不默认当 True。
4. **目标实例化与错误反馈**：原输入保留 dtype，禁止 `torch.Tensor(...)` 的隐式 dtype 改写。当前已实现按名称/位置的 dtype、rank 和数值下界错误模式，将其送回约束求解并保存错误→约束→复查轨迹；其他错误显式保留未识别状态。目标输入绑定由图数据流解决；若已知约束要求改变原始数据，主任务终止，新输入只进入 descendant 轨道，不伪造安全修复。
5. **独立目标执行**：转换成功后导出可单独运行的目标脚本与模型，由共同 CPU 执行器观察 ATen 运算。转换失败与目标异常分开；目标端不借用 TF 完成计算。
6. **生成与范围扩展**：补齐 SMT 解到样例的连接、解阻断和范围调度作为组件。覆盖率停滞 T=1000 后在约束内扩展值/shape/独有参数，再将 T 倍增。当前主实验只测原始种子迁移，不启动20,000次/API的原生 fuzz campaign，不把这些后代加进 S/P。Python 覆盖证据不冒充 C++ 插桩覆盖率。

ONNX schema 不等于完整 PyTorch kernel 约束。当前发行包未提供全部 C++ 源码；明确记录此重实现边界。若某个已识别的关键约束无法解析，应报告约束分析未完成；若转换器没有实现对应算子，属于支持范围失败。两者必须分开，不能用“原方法不支持”掩盖未实现功能。

实际接通的 PyTorch 实现谓词抽取目前覆盖直接消费原始二维输入的 MatMul（`meta_mm`）；其他算子使用 profile、图和运行反馈证据。通用 Python/C++ 谓词解析器通过组件验收，不能据此声称所有算子实现约束已挖掘。本次报告必须沿用受限重实现名称及此覆盖边界。

## 6. 配置

机器可读配置见 `configs/protocol.json`，实际依赖版本见 `configs/runtime.json`、`configs/requirements.runtime.lock.txt`。

| 项目 | 固定设置 |
|---|---|
| Python | 本目录 `.venv/Scripts/python.exe`，基于现有 tf_env 的 Python3.10.18，继承相同框架包 |
| 框架 | TensorFlow2.20.0、PyTorch2.7.1 CPU、NumPy1.26.4，与复用 CRAFT 主框架一致 |
| 转换/求解 | tf2onnx1.17.0、ONNX1.19.0、onnx2torch1.5.15、Z3 4.12.2.0；ONNX opset17 |
| 执行 | CPU，单线程，固定 seed20261116；每个目标60秒，图构建/转换子进程120秒 |
| 资源 | 每张量最多1,000,000元素，每任务10,000,000元素；并发1 |
| 修订 | 可选后代探索最多3次错误约束修订；原始冻结种子若无可证明安全的表示修复则终止，不伪造三次重试 |
| 数值诊断 | atol=rtol=1e-5；只作差异证据，不决定S/P |
| LLM | TensorScope路线无需LLM，本轮0请求；禁止GPT和自动LLM回退 |
| 如未来确需LLM | 先修订方法协议，限阿里 DashScope qwen-plus系列；不能把新增LLM变体冒充原生TensorScope |
| 密钥 | 不落盘、不进入日志或生成程序；本轮不需要读取用户密钥 |

新增依赖安装于本实验 `.venv`，未改旧实验或上游环境。onnx2torch/Z3 从本机已有 pip 缓存恢复原wheel并离线安装，wheel指纹见 `configs/offline_wheels.json`。不使用上游 `.repro` 的旧TF2.12/Torch2.0环境承担主对比。

## 7. 意图审查

复用共同 `code/intent.py` 六项检查：核心运算、输入结构/数据、参数、边界、原测试性质、无绕过。代码/图/输入哈希、ATen轨迹和参数证据辅助人工审查；不由生成器自评，也不凭结果相等自动通过。

TensorScope所有S中的样本需要两名独立审查者；分歧由第三人裁决或保持uncertain。尚未完成时P_final=null。选定CRAFT版本的审查原样导入，只校验来源和口径，不重新生成标签。结构化种子没有记录的断言标为unknown/not_applicable，不能声称完整原生测试语义均已保留。

## 8. 顺序、命令和门禁

所有命令在本目录运行。准备验证：

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 .\code\run_experiment.py verify
```

verify只校验来源、配置及**独立合成fixture测试**。不读取用户密钥，不对12条正式任务做转换/执行，不调用CRAFT。日志与门禁记录写入 `results/verification/`、`results/preparation/readiness.json`。

关键合成反例包括：int64最大值保持、非有限/缺失数值观察不能误报SAT、实际生成数组满足交集/差集、错误约束影响下一次采样、覆盖停滞实际改变后续值域/shape，以及多输入和多节点真实转换后的PyTorch执行。准备验收不将跳过的测试视作通过。

准备阶段结束时 `configs/authorization.json` 的pilot/full均为false，驱动拒绝提前启动。用户后续已分别批准小批量和TensorScope独立全量，授权与运行记录均已保存。小批量执行所用命令如下；不要为启动全量重跑小批量：

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 .\code\run_experiment.py pilot --run-name pilot_v1
```

该命令只运行TensorScope，CRAFT通过只读导入参与配对。逐条保存转换、约束、失败、目标执行和待审工件。填写两人审查 `reviews.csv`（有分歧时另存第三方裁决）后复算：

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 .\tools\recompute_comparison.py --run-name pilot_v2_20261117
```

小批量验收条件是：12条全部终态；工程实现和来源无未解决错误；所有可执行结果审查完毕；分母、ID、输入/代码指纹一致。**不以任一方法获胜或达到指定成功率作为验收条件。** 修复工程错误时保留旧次记录，不选择性拼接成功项。

将工程复核证据写入该次 `campaign.json` 的 `engineering_review`（`passed`、审查者及证据路径）后，可调用 `accept-pilot --run-name pilot_v1` 固化验收。该入口只读结果并检查审查完整性，不执行任何方法。

TensorScope独立全量已满足用户授权和小批量验收，按[全量说明](FULL_RUN.md)执行。每个新增源用例在方法执行前冻结并预检，所有1053条保留终态处置；资格未全部明确时不发布最终N。两方法配对比较仍需完整CRAFT证据与输入核对，历史成对驱动门禁不变。不得增加CRAFT运行路径，也不能在缺少配对证据时直接对1053条发布两方法比较结论。

## 9. 验收产物与证据

- `sources/`：两篇论文、TensorScope上游代码、CRAFT既有来源快照。
- `data/`、`inputs/`：原始集合、12条固定小批量、源工件及CRAFT结果/审查；来源SHA256。
- `code/`：TensorScope补齐、只读CRAFT导入、共同执行/意图审查、带授权门禁的驱动。
- `tests/`：独立合成单元/组件测试，包含真正的转换执行链、约束数据流、错误反馈、失败分类、计数和禁止提前启动。
- `results/preparation/readiness.json`：必要验收是否通过、代码锁、实际依赖、CRAFT复用校验、未启动实验状态。

验收仅证明已具备启动本次固定种子小批量的工程条件。作者历史六框架完整评估、全部C++ kernel约束、ASan/UBSan、CVE和模型安全影响复现不在本任务中。
