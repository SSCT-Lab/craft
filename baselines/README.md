# DLLens / Gandalf / MirrorFuzz 复现接入

Git 与大体积证据包的分发、恢复和校验方式见 [分发说明](DISTRIBUTION.md)。压缩包不进入 Git 历史；当前 Release 是否已发布以 [资产清单](release_assets.json) 为准。历史绝对路径与跨机器审核限制也在分发说明中列出。

本目录接入三项原始工具的版本、检查、原生运行入口和评估记录。已完成 **PT→TF 700 例**及 **TF→PT 805 例**固定源输入迁移实验，见 [双向结果](reports/directional_comparison/README.md)、[PT→TF 协议](FIXED700.md)、[TF→PT 协议](FIXED805.md)和 [baseline API token 报告](reports/task_usage/2026-12-08/README.md)。2026-12-08 补齐的 TF→PT 最终 S/P 为 DLLens 667/578、Gandalf 184/152、MirrorFuzz 390/227，分母均为 805。这条适配路径与原论文完整 fuzzing/DQN 复现分开；P 已由两位独立 agent 全量审核，保留来源与不确定项，不能以数值诊断代替，也不称为人工金标准。

原始公开 artifact 的完整 fuzzing 仍存在源码/数据缺口，正式服务器活动按用户安排后续开展。早期本机组件验证包含真实 BGE-M3 缓存、DLLens 发布的输入与 counterpart，以及 Gandalf 官方示例的双框架推理，可用 `python -m baselines check-components --output baselines/work/recheck` 重跑。组件记录不混入新的 700 例结果。

先查看 [当前汇总](reports/comparison.md)、[缺口清单](BASELINE_GAPS.md)、[统一配置](configs/server.template.json)、[LLM 与环境使用说明](LLM_ENVIRONMENT.md)。原有 ONNX/X2Paddle 转换比较和 12 个方向的历史结果保持原样。新增统计不会把转换成功率当作端到端 bug 检测能力。

2026-11-17 已从 Gandalf 官方 master 恢复 288 个缺失源码文件，并接入 MirrorFuzz 公开预处理脚本；完整结果与仍缺环节见 [官方源码与数据流程追溯](ARTIFACT_RECOVERY.md)。

## 命令

在 CRAFT 根目录使用 Python 3.10+；接入层仅依赖标准库。不要用根目录 `pytest` 收集整个仓库的框架官方测试。

```bash
python3 -m baselines --help
python3 -m baselines fetch
python3 -m baselines recover --tool gandalf
python3 -m baselines doctor
python3 -m baselines env
python3 -m baselines probe --timeout 45
python3 -m baselines scope
python3 -m baselines plan
python3 -m baselines report
python3 -m unittest discover -s baselines/tests -v
```

`fetch` 获取 `sources.lock.json` 中的精确 commit，使用 sparse checkout 避免下载 Gandalf 的历史权重作为运行输入。源码位于被忽略的 `baselines/vendor/`，没有把第三方源文件拷贝进 CRAFT 的版本历史。已有目录或版本冲突不会被覆盖。`doctor` 存在阻塞时返回退出码 2；`probe` 仅导入入口模块，失败也返回 2。导入成功不代表端到端运行成功。`probe` 有进程组超时控制，但不是安全沙箱。

## 服务器准备

```bash
cp baselines/configs/server.template.json baselines/configs/server.local.json
python3 -m baselines --config baselines/configs/server.local.json doctor
python3 -m baselines --config baselines/configs/server.local.json probe
python3 -m baselines --config baselines/configs/server.local.json plan
```

所有配置中的相对路径均相对 CRAFT 根目录。`tools.<name>.python` 应填写相应独立环境的 Python 绝对路径，避免三个工具的依赖冲突；不要把 LLM key 写进 JSON。模板中的版本和模型为空是有意的，不能从当前 Mac 环境推断投稿实验配置。

模板预设 PyTorch/TensorFlow、CPU、单进程、种子 `[17, 42, 2026]`、每工具每种子 3600 秒。这是可修改的起始预算，不是已验证的论文参数。Gandalf 的原生单位是模型；MirrorFuzz 的 OneFlow/Jittor 和 CRAFT 的 Paddle/MindSpore 没有共同支持范围，不能作为三工具同范围结果混合汇总。

先补齐 [artifact 缺口](BASELINE_GAPS.md)，然后填写框架版本、三个 manifest 路径、DLLens counterpart/constraint 数据目录、MirrorFuzz 的 LLM 和框架解释器路径。`scope_manifest` 应保存语义审计后的 API 范围；`seed_corpus_manifest` 应记录输入数据清单、SHA256 和来源；`hardware_manifest` 应记录机器、OS、驱动、设备与线程配置。MirrorFuzz 还需要历史 bug 截止日期和数据快照。

如果取得作者的完整仓库或维护了补丁分支，应将来源 URL 和 commit 更新到 `sources.lock.json` 并重新检查；已有补充源码锁 `recovery.lock.json` 也须相应审核。不要通过删除检查项掩盖缺失模块，也不要拿空实现填充 `CNNEnvironment` 或约束捕获器。完整性检查是已发现问题的检查集，并非“通过即可复现”的保证。

```bash
# 默认遍历配置内全部种子；当前公开版本会记录 blocked 并返回 2。
python3 -m baselines --config baselines/configs/server.local.json run
# 单项、单种子诊断
python3 -m baselines --config baselines/configs/server.local.json run --tool dllens --seed 42
python3 -m baselines --config baselines/configs/server.local.json report
```

每次运行使用新目录，保存 `run.json`、命令、日志、源码审计。通过前置检查后才复制原生代码到该运行的 `work/`，记录文件 SHA256 和 `portability.patch`。失败、超时、缺少数据与正常退出分别记录；不会复用官方历史结果。全进程组 wall-clock 预算包含加载开销。bootstrap 为生成器设置 Python/NumPy 随机种子，DLLens/Gandalf 还设置 Torch/TF 种子并检查导入的框架版本；外部 LLM 和生成子程序的随机性仍须单独核验。

原生启动路径：DLLens 调用 `codes.program_generator`，目前只覆盖**预生成 counterparts 的测试阶段**；Gandalf 调用原始 DQN；MirrorFuzz 调用 `MirrorFuzz.py`，在工作副本写入配置，替换写死的 Python 路径、修正 bug 池读写目录，并保留官方 API CSV（若缺失则从已发布 metadata 生成）。适配不改算法。上述工作副本路径有测试，但三条端到端路径尚未跑通。

## 论文依据的本地补全

2026-11-18 新增独立 DLLens/Gandalf 核心组件和 MirrorFuzz 字段级缓存构建器，见 [方法差异与使用流程](REIMPLEMENTATION.md)。官方、历史源码恢复、本地重实现分开标识；`implementation_profile` 默认 `upstream`，本地实现需显式选 `paper_reimplementation_v1`。DLLens/Gandalf 组件尚未接入完整 baseline，启动检查继续阻塞；MirrorFuzz 可校验并接入真实缓存，但历史语料、范围审核和服务器验证仍待补齐。

新运行记录和比较表包含实现 profile/来源/代码摘要，旧记录标为 `legacy_unrecorded`。不能把本地实现的结果合并进官方复现行。

## 配置的执行边界

已实施：精确源码版本检查、输入/配置存在性检查、独立工作副本、生成器种子、单进程、全运行时间上限、日志与源码哈希、失败状态、历史结果接入。MirrorFuzz 的 `timeout` 和生成次数、Gandalf 原生时长、DLLens 原生时长/测试数量通过配置传入。新增 controlled LLM 客户端传递模型、认证、采样和超时，记录 usage、限制请求数并按已结算 token/费用停止后续请求；限制边界见 LLM_ENVIRONMENT.md。

仍待实现和验证：共同 scope 的原生过滤与重放；CRAFT 新实验统一启动；全部原生结果到 `events.jsonl` 的逐用例导出；DLLens 合成/约束提取阶段预算；统一 case timeout；真实 LLM 服务兼容性与全部预处理阶段用量；统一 oracle；覆盖率插桩；MirrorFuzz 独立解释器版本与子程序种子。token/费用按响应结算，不能宣称绝对硬上限。当前报告固定 `comparable=false`，直到共同实验条件经过验证。

## 评估口径

`scope` 从已有 PT/TF 两方向分析报告和原始工具 API 名单生成 `api_candidates.csv`。`both_api_names_listed` 只表示双方名称都出现，不表示同一 counterpart 被成功生成或语义等价。Gandalf 的 92 个 grammar 操作名独立导出，不做猜测性的框架 API 匹配。

`report` 读取 12 个方向各自最新的 `analysis_report_*.csv`，保留来源 SHA256；这些报告来自不同日期，不合成新的实验批次。不一致迭代不是候选独立 bug，双方得到比较结果的迭代也不是独立有效测试。

新运行的原生 collector 后续应每个生成测试写一条 `events.jsonl`，不是每次修复尝试写一条。例子仅说明格式：

```json
{"test_id":"seed42-api001-0001","unit":"api_test","valid":true,"candidate":false,"evidence":"raw/api001-0001.json","evidence_sha256":"<SHA256 of evidence bytes>"}
```

`valid` 需证明按该工具的有效性定义完成执行；跨库差分还须通过输入对齐、成功执行与可比输出检查。Gandalf 使用 `model_test`。崩溃测试可以 `valid=false,candidate=true`。JSONL 中 ID 必须唯一，证据文件必须位于当前 run 内且哈希一致。没有事件日志/空日志的计数为 `null`，不能以进程退出码或文件数量推算有效测试。

确认结果由人工核验后写入 `confirmed_bugs.json`：

```json
[{"bug_id":"framework-root-cause-001","status":"confirmed","issue_url":"https://github.com/OWNER/REPO/issues/NUMBER#issuecomment-COMMENT","test_ids":["seed42-api001-0001"]}]
```

必须链接维护者确认/修复的证据，并关联本轮 test ID。按 `bug_id` 去重，Pending 和自动候选不计为确认。没有核验文件时显示未测量，不显示零；人工审计后确实为零才写空列表。覆盖率当前保持 `null`，直到共同构建与插桩完成。历史论文的 bug 数、官方仓库历史结果和本次运行结果不能相加。
