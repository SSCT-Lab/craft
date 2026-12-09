# Baseline 接入与实验缺口（更新至 2026-11-18）

2026-12-04 阶段更新：下文保留原论文完整 fuzzing/DQN 的历史缺口记录。新增的 PT→TF 固定源迁移适配已完成 DLLens、Gandalf、MirrorFuzz 各 700 例，真实调用、执行、缓存和逐例证据见 [固定源实验](FIXED700.md) 与 [统一结果](reports/fixed700/comparison.md)。本次成功接入这些适配，不代表缺失的原始生成环境、历史 crash 语料或完整搜索流程已恢复。两类实验与环境须分别引用。

2026-11-18 更新：新增 DLLens 的属性约束/受限 Z3 求解/输入变异组件、Gandalf 的顺序 CFG/奖励/策略核心，以及 MirrorFuzz 本地字段级 dense-cosine 缓存生成器。具体方法差异、配置、仍未集成的部分见 [重实现说明](REIMPLEMENTATION.md)。DLLens/Gandalf 仍是组件级实现；MirrorFuzz 的候选缓存已用真实 BGE-M3 生成，冻结 issue 语料和范围审核尚未完成，不能直接作为正式 baseline 运行。

本轮完成官方源码锁定、本机导入诊断、统一配置和评估汇总接入。按用户确认，正式实验后续上服务器。本轮没有生成可用于论文排名的新 baseline 数值。

## 三项工具的阻塞证据

| 工具 | 官方固定版本 | 已核实的阻塞 | 需要补齐 |
|---|---|---|---|
| DLLens | `0f617e92c34d60bfdd3bc06d80c17d938879ed9c` | 缺 logger/catcher/mutator/static analysis 模块；公开求解器缺 solve/validate_constraint；生成器还缺绑定及 scalar/list/输入转换类 | 本地已补算法子集，仍需完整 CFG、错误反馈、类型/转换、生成循环适配和 counterparts/constraints；核实 TOSEM 扩展版与原论文关系 |
| Gandalf | main `4af3b2f` + master 补充 `24fe2e1` | 已恢复 288 个源码文件，包括 bottleneck、解释器、训练/测试与 jittorsummary；全部公开提交仍缺 `CNNEnvironment` | 完整生成环境、数据集、框架版本及 MR 实现核验；组合源码的运行时兼容性仍待验证 |
| MirrorFuzz | `cf7e2d88c09d3691037e58cab0a71e85e3b53b74` | 历史 issue/标注与作者 target_filtered 未发布；官方生成器不匹配字段缓存消费者 | 本地字段级构建器已补，待冻结语料、语义 scope 审核、正式范围的缓存和原生运行验证 |

来源：[DLLens 官方仓库](https://github.com/maybeLee/DLLens/tree/0f617e92c34d60bfdd3bc06d80c17d938879ed9c)、[Gandalf 官方项目页](https://sites.google.com/view/gandalf4dll)、[Gandalf 固定源码](https://github.com/Gandalf401/Gandalf/tree/4af3b2f01a9ac4601d8ccaf5d705c11e652a163d)、[MirrorFuzz 固定源码](https://github.com/MirrorFuzz/MirrorFuzz/tree/cf7e2d88c09d3691037e58cab0a71e85e3b53b74)。检查记录见 [artifact_audit.json](reports/artifact_audit.json)，实际导入错误见 [本机 probe 目录](reports/probes/local)。这些是当前固定版本的实测问题，不是对整个方法不可复现的推断。

DLLens README 的 requirements 标明 `openai==0.27.2`、`tensorflow==2.10.0`、`torch==2.1.0`；本机主 Python 为 Torch 2.9.1 / TensorFlow 2.20.0 / OpenAI 2.14.0，不能视为匹配环境。镜像、依赖求解和 CPU/CUDA 行为要在服务器独立核验。更换服务器本身不能修复缺失源码。

MirrorFuzz 在补充 `python-Levenshtein`、`json5` 等依赖的独立环境中已成功导入；[隔离环境记录](reports/probes/isolated/mirrorfuzz.json) 与 [包版本](reports/probes/isolated/environment.json) 已保存。这只能排除最初的依赖导入错误，不能替代缺失的数据。工作副本的配置写入、路径替换、官方 API CSV 保留和导入也已验证，见 [staging_check.json](reports/staging_check.json)。没有调用 LLM，也没有运行生成测试。

## 现有评估还能复用什么

- 已接入 12 个方向的历史统计，保留方向、算子数、执行迭代、比较迭代、不一致迭代、原文件哈希。保持历史身份，缺少共同预算和环境证据。
- PT→TF 366 条、TF→PT 128 条，共 494 条历史算子记录；365 条在 DLLens 和 MirrorFuzz 的两侧 API 名单中均出现。这只是名称候选，不能作为最终共同测试集。
- Gandalf grammar 中可提取 92 个操作名；尚无经过审计的 CRAFT 对应表。其模型测试数量不能和 API 测试数量使用同一个分母。
- 保留现有 `component/filter_fuzzing_candidates.py` 和 triage 结果，没有把筛选保留项自动提升为确认 bug。

## 正式比较前的交付项

1. **完整 artifact 与环境**：拿到缺失模块/数据，固定作者版本或明确补丁分支；在服务器构建每工具环境，记录 Python、框架、编译选项、驱动、设备和依赖。原生方法复现与统一版本实验分别报告。
2. **共同任务和数据**：审计 PT/TF 候选 API 的语义、布局、dtype、默认值和边界；冻结输入、counterpart、约束与历史 bug 快照，防止 MirrorFuzz 使用评估后已知 bug。模型层与算子层分开，或明确 Gandalf 模型→算子归因规则。
3. **真实执行适配**：补充原生 scope 过滤、逐测试事件导出、独立重放与重试归属；将 CRAFT 新实验也接入相同运行记录。DLLens 当前入口只有预生成 counterpart 测试阶段，合成和约束提取需另外计时，不能称为同预算端到端。
4. **预算和 oracle**：落实共同 wall-clock、并发、单例超时；固定整数、NaN/Inf、绝对/相对误差和异常行为判断，逐工具验证生效。2026-11-17 已接入共享 LLM 模型/采样/请求预算与 usage 结算，见 [LLM 与环境补齐](LLM_ENVIRONMENT.md)；真实服务及全部预处理阶段仍待验证，统一 oracle 尚未接入。
5. **指标和审计**：有效测试数、覆盖 API 数、同构建 branch/line coverage、唯一候选、唯一确认 bug、time-to-first-bug；人工拒绝原因、审核时间、历史/新增 bug 分开。多种子给出逐轮结果、均值/离散程度，不用单次最优值。
6. **仍不能由三个 baseline 替代的修订实验**：独立映射准确率；无反馈/通用反馈修复消融；guided/unguided fuzzing；替代 LLM 与分阶段成本；完整候选→人工审计→报告→确认漏斗。现有 review 还点名 TensorScope、XAMT、CrossProbe，增加这三项不能自动解释其余工具缺席，需要另行比较或提供具体证据。

优先级：先获取完整 artifact，随后锁环境与共同数据，再做少量可复现测试，最后才启动多种子同预算实验。当前 `report` 显式保持 `ranking_available=false`，不会把缺失结果填为零或写进已有论文结论。

2026-11-17 环境补充：已提供三个 Linux/Python 3.10 依赖锁文件，并在独立本机环境补齐 pymongo、Z3、lark、tree-sitter、Graphviz Python 包、Levenshtein、json5。CRAFT 两个迁移入口与两种 PT→TF fuzzing 入口导入通过。Gandalf 的 jittorsummary 源码已从官方 master 恢复，Jittor 运行时仍待服务器处理；DLLens 另查到缺失 `utils/static_analysis_utils.py`，这是源码而非 pip 依赖。完整历史搜索、恢复命令及 MirrorFuzz 流程断点见 [官方源码与数据流程追溯](ARTIFACT_RECOVERY.md)。
