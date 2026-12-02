# CRAFT 与 XAMT 2025 的 TensorFlow→PyTorch 对比方案

本实验比较固定 TensorFlow 源用例的跨框架可执行适配能力，主指标为可运行数量 S、成功率 S/N 和保留核心测试意图的可运行数量 P。CRAFT 全部使用其他实验已有的兼容记录，本目录没有 CRAFT 执行入口。当前阶段只完成准备、论文机制补齐和独立合成验证；12 条小批量与全量都等待用户后续确认。

## 1. 方法与结论范围

CRAFT 基线为现有**完整方法的映射补齐版**：保留初始重构、最多三轮执行反馈修复、按修复深度分配最多三轮差异引导变异及验证。它来自 `craft_vs_crossprobe/tensorflow2pytorch/extensions/matcher_ablation_20261117/results/p1` 的 `cf` 组，与正在进行的 `full3_20261117` 使用同一版本。12 条原始源用例及数据不变，既有结果为 N=12、S=12、P=11；唯一 changed 记录涉及 max_pool 的 SAME padding 窗口偏移。这是已有结果的只读复用，不是本次新实验结果。

早期完整 CRAFT 的 S=11/P=10 属于映射补齐前的不同版本，只作历史记录，不能与本次主基线混用。复用的程序、输入、参数、修复/变异谱系、执行轨迹、双人意图审查和哈希都保存在 `inputs/reused_craft/` 与 `data/craft_reuse_manifest.json`。

XAMT 固定作者 2025 年 `v1.0.0`、提交 `273327b8667519f5af4b2340a43320b52e634476`。公开代码缺失完整自动匹配、输出比较和方差反馈闭环，因此本实验的名称为 **“XAMT 2025 论文机制补齐的固定源用例适配”**。它不读取 CRAFT 的目标映射、生成答案、修复记录或成功标签；不增加 LLM 转换、执行反馈修复或 2026 年 Xamt++ 的匹配机制。

该任务评价既有测试复用，不能据三个主指标直接推断缺陷发现能力优劣，也不声称复现 XAMT 历史五框架的匹配总量、覆盖率和 bug 数。

## 2. 数据、分母与 CRAFT 复用

原始 CRAFT 集合为 **210 个 TensorFlow API、1,053 条源用例**。直接复用其他实验已经物化和预检的源数据，不能重新随机生成输入来迁就 XAMT。

| 数据层 | 数量与文件 | 用途 |
| --- | --- | --- |
| 完整原始集合 | 1,053；`data/all_cases.source_only.jsonl` | 保留全部原始任务和处置原因 |
| 共同正常执行集合 | 805；`data/eligible_cases.source_only.json` | 后续全量主分母 N |
| 共同排除集合 | 248；`data/source_exclusions.json` | `source_failed=199`、`expected_source_error=14`、`fixture_error=35` |
| 已冻结小批量 | 12；`data/pilot_cases.json` | 与既有 CRAFT p1 相同 case ID、数值、shape、dtype、参数和随机种子 |

35 个 fixture_error 是已有工程物化限制，不能称为语义无效测试。14 个预期源异常用例属于独立负向测试范围，当前正常返回轨道对两方法一致排除。这里的“全量”指正常执行主分母 805，同时完整报告 1,053 条的源端处置；不能声称已经在 1,053 条上成功迁移。

公共源端排除在 XAMT 输出出现前已经冻结；XAMT 无映射、参数无法表达、生成失败和目标失败仍进入共同 N。不得将 XAMT 能匹配的子集改成主分母。输入文件、源意图合同及四类 fixture 按原哈希复制；source-only 数据逐层移除 CRAFT 目标映射字段。归档 source.py 保持原字节且可能含历史路径，只作为证据，不在准备阶段运行。

全量 CRAFT 由另一个正在运行的实验产生，本次只读导入。本次导入快照于 **2026-11-17 18:07:43（北京时间）**读取到 367 个完结任务，仍缺 438 个；已有可执行结果中 61 个尚未完成独立意图审查，P 记为 null。它是带时间戳的部分快照，不能用于全量排名。后续只刷新外部已完成记录，不在本目录补跑 CRAFT。

## 3. 指标和意图审查

计数单位为 `(source_case_id, TensorFlow, PyTorch)`。每个原始任务每方法最多贡献一个成功；修复重试、多个匹配候选与 fuzzing 子样本不增加样本数。XAMT 的“迁移”具体指使用其 API 对应关系和输入对齐，实例化同一源用例的目标调用。

| 指标 | 判定 |
| --- | --- |
| S | 统一执行器下，目标代码正常完成且实际观察到 PyTorch 运算；不以输出数值相等作为条件 |
| S/N | S 除以相同阶段冻结的 N；小批量为 12，全量正常执行轨道为 805 |
| P | S 中经独立证据审查、最终标为 preserved 的数量 |

统一执行器、静态源框架计算检查、日志截断、超时清理与 Torch 运行轨迹复用既有实验的测量实现。目标 API 是否被调用提供审查证据，不能用 CRAFT 的映射作为 XAMT 正确答案。调用异常不能因为被吞掉或转成字符串而算运行成功。基础设施中断使 run_state 保持未完成，不能汇总截断成功率。

合成检查发现既有执行器对 class 的具名构造函数追踪会在初始化完成前读取对象 repr，造成测量异常。本次保持执行器原字节不改；对 class 不启用该可选具名追踪，仍收集通用 ATen 运算和实际张量证据，并将所选目标类名写入审查记录。函数目标继续启用具名追踪。S 的正常结束与实际Torch运算条件一致；类调用P需根据实际运算轨迹复核，不能伪造具名调用证据。该差异应在结果中保留。

P 使用与既有 CRAFT 相同的六项审查：核心运算、输入及结构、语义参数、边界条件、原测试明确编码的属性、无绕过。布局等价变换允许，但重采样输入、删除特殊值、改变轴或 reduction 不能视为保留意图。输出不一致可能是框架缺陷，不自动判 changed；相等也不能证明 preserved。结构化源种子未记录的原始断言不能事后补成要求。

全部可运行 XAMT 结果导出 `reviews_template.csv`，两名独立审查者按证据填写为 `reviews.csv`；分歧或证据不足保留 uncertain，缺审查标 pending。只有完整 preserved 计入 P；审查未完成时最终 P=null，并可另列已确认下界。完整表同时报告 changed、uncertain、pending，应满足 S=P+changed+uncertain+pending（P 已全部审定时）。

## 4. XAMT 补齐范围与实现边界

逐项论文定位、原代码缺失证据与未指定参数见 [XAMT_RECONSTRUCTION.md](XAMT_RECONSTRUCTION.md)。实现集中在 `code/`：

| 环节 | 实现与核对方式 |
| --- | --- |
| API 知识目录 | `xamt_docs.py` 从独立完整公共 runtime 文档快照恢复签名、文档参数类型和重载；固定版本和哈希，不从 CRAFT 映射提取目标候选 |
| 三阶段匹配 | `xamt_matching.py`：名称 Levenshtein≥0.5，真实 Sentence-BERT 描述排序，relative margin≥0.3 选首位否则 top3 API，结构分数恰为2；未知类型和未解析 variadic 不假定一致 |
| 反向查找 | 先按原论文 PyTorch reference→TensorFlow 建立对应关系，再反查 TF 源 API；重载不占据多个语义 top3 名额，保留选中的双方 signature variant |
| 固定源适配 | `xamt_adapter.py` 绑定冻结输入与参数，导出独立 Torch 调用；控制参数在匹配时过滤，不授权在调用时删除。明确类型的标量和 Shape 从冻结数组做值转换，Tensor 保留 dtype |
| 对应关系诊断 | `xamt_validation.py` 提供10个普通共同输入、最大绝对误差严格小于0.001的独立诊断；不拿真实12条迁移任务提前试跑，不用该诊断重写主分母 |
| 方差反馈搜索 | `xamt_fuzzing.py` 提供500次/API预算、0.001最小改进、20次停滞重启、低分概率接受和合法性回调；用独立合成回调验证，不混入主指标 |
| 检测与执行 | `xamt_oracles.py` 区分Crash、NaN、方差≥0.1的不一致、结构和非有限差异；运行时错误与确认进程崩溃分开，输出比较不替代 S/P |
| 复用与计数 | `craft_reuse.py` 只读证据导入、逐文件核验、同分母检查；`intent.py`/`execution.py` 使用既有测量口径；`run_experiment.py` 只有 XAMT 的运行路径 |

当前函数调用和明确列出的单输入无状态层可由确定性绑定器处理。缺少可靠 forward/冻结状态信息的其他 class、未知签名或无法表达源参数的接口明确记不支持，不猜测随机权重或更改源输入。该恢复范围限制了当前文档可匹配覆盖，应在结果解释中报告；它不是任意 TensorFlow 程序转译器。目录里 opaque API、匹配阶段拒绝和调用阶段不支持都有明确记录，不能把基础实现缺失伪装为方法失败。

原论文没有公开 SBERT checkpoint、relative margin 分母、完整参数别名表、逐元素方差如何缩成标量及全部扰动规则。本实验选择已训练的 `sentence-transformers/all-MiniLM-L6-v2`，revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`；attention-mask mean pooling、L2 归一化、256 tokens。相对 margin 使用 `(s1-s2)/max(abs(s2),1e-12)`，方差标量为对齐数值元素的总体方差均值；这些选择全部留档，不称为作者原始权重或完整历史实现。

公共文档匹配准备已使用真实本地 SBERT 编码器，输出目录、嵌入缓存和全部候选审计。它只处理文档，没有执行评估用例或产生 XAMT 的 S/P。匹配分数和输出不相等均不能自动产生意图审查结论。

## 5. 实验配置

机器可读配置为 [../configs/protocol.json](../configs/protocol.json)，最终运行前与代码、数据、模型一起冻结。

| 配置 | 固定值 |
| --- | --- |
| 方向 | TensorFlow→PyTorch |
| 目标执行解释器 | `D:/anaconda3/envs/tf_env/python.exe` |
| 运行环境 | TensorFlow 2.20.0、PyTorch 2.7.1+cpu、NumPy 1.26.4；与复用 CRAFT 相同 |
| 匹配辅助解释器 | `D:/graduate/CrossProbe_original/.repro/venv/Scripts/python.exe`；只用现有 torch/transformers 加载真正的 SBERT，不使用 CrossProbe 学习结果 |
| 执行条件 | CPU；1线程；源任务既有 seed（总协议种子20261116）；每目标用例60秒 |
| XAMT 原始环境差异 | 原论文 Python 3.9.20、Torch 2.2.1、TF 2.16.1；本次统一至已有 CRAFT 环境，明确为版本兼容适配 |
| 每任务候选 | 按匹配准备时冻结的描述分数/名称/variant顺序选首位；不按执行成功或P选取 |
| 原始用例重试/修复 | XAMT 不加入 CRAFT 式反馈修复；只有一份确定适配结果 |
| 生成式模型 | 本流程不需要，不调用GPT/Qwen生成转换代码。若另有必要的辅助生成步骤，仅允许阿里Qwen Plus系列，单独标注，不替代SBERT |
| 密钥 | 不落盘、不复制到证据或子进程；本次准备没有付费模型请求 |

## 6. 具体步骤与停止点

1. **冻结与源码审计**：核对2025 tag/commit、Zenodo归档和原始191文件；保留 `D:/graduate/XAMT` 新版目录。原上游不修改，补齐只写本实验子目录。
2. **只读复用 CRAFT 和源语料**：导入p1的12条完整结果及独立审查；全量处置与fixture覆盖1053条。逐文件验证哈希，不执行任何历史源/目标程序，也不调用 CRAFT。
3. **完成方法补齐**：按第四节恢复匹配、绑定、执行/计数和独立方差组件；每项缺口与实现选择写入补齐说明。不要把2026代码当2025缺失模块。
4. **准备验证**：运行合成单元测试、真实SBERT语义编码与模型哈希检查、环境导入检查及另造输入的Torch适配执行。保存 `validation/readiness.json`；此阶段禁止读取12条任务生成并执行XAMT迁移代码。
5. **本轮到此停止**：`authorization.json` 中pilot/full均false，无XAMT小批量或全量记录。准备成功仅表示后续可在用户确认后开始12条pilot。
6. **后续获准运行pilot**：仅改变已授权阶段开关，复核代码/工件锁后以新run-name运行XAMT，逐任务保存映射、绑定、目标代码、原始日志、轨迹与明确失败终态；CRAFT只读复用。两方法同一12个ID。
7. **完成pilot审查与验收**：核对没有实现/测量错误、记录覆盖12条且无截断；完成全部可运行结果的独立意图审查，汇总两方法三个指标及失败类别。验收不要求XAMT或CRAFT达到预设胜率，正常方法失败要保留。
8. **后续扩大全量**：先取得外部805条兼容CRAFT终态及全部必要P审查，只读刷新快照；源/模型/方法锁与pilot一致、pilot验收和后续全量授权都满足后，仅运行XAMT全量。若方法或共同输入发生改变，应重新核验适用的pilot，不能用旧pilot给新实现放行。

`run_experiment.py` 在读取评估case、创建运行目录前检查授权；full还检查pilot代码/工件锁及完整CRAFT证据。中断运行不能汇总，旧代码结果不能重新给新代码生成通过标记。CRAFT外部全量证据刷新本身不要求重跑CRAFT，也不应让未变的XAMT方法重新生成结果。

## 7. 命令和产物

以下在仓库根目录执行。重新核验准备（不执行benchmark case）：

```powershell
& 'D:/graduate/CrossProbe_original/.repro/venv/Scripts/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/code/run_experiment.py verify
```

以下是用户确认后才可执行的命令，当前会被关闭的阶段开关拒绝：

```powershell
& 'D:/graduate/CrossProbe_original/.repro/venv/Scripts/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/code/run_experiment.py pilot --run-name pilot_v1
# 填写新运行目录中的 reviews.csv 后
& 'D:/graduate/CrossProbe_original/.repro/venv/Scripts/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/code/run_experiment.py summarize --run-name pilot_v1
# 全量还必须先取得完整外部 CRAFT 记录并通过 full 门禁
& 'D:/graduate/CrossProbe_original/.repro/venv/Scripts/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/code/run_experiment.py full --run-name full_v1
```

目录：`code/`补齐与测量实现、`configs/`协议与关闭开关、`models/`固定SBERT、`data/`中性输入与匹配准备、`inputs/`只读证据、`tests/`独立合成测试、`validation/`准备验证。以后真正运行的结果才进入 `results/<run-name>/`。
