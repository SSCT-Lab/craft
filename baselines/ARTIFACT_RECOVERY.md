# 官方源码与数据流程追溯（2026-11-17）

后续更新（2026-11-18）：此文保留官方来源恢复的历史结论。用户授权论文依据的本地补全后，已另行实现 DLLens/Gandalf 核心组件和 MirrorFuzz 字段级缓存生成器，见 [本地重实现说明](REIMPLEMENTATION.md)。这些新增代码不是从官方历史恢复的源码，不能据此把原始 artifact 缺失状态改成完整官方复现。

本轮检查官方分支、标签、release、PR、issue 和全部可达历史提交。DLLens 共 11 个提交；Gandalf 的 main/master 共 12 个；MirrorFuzz 共 12 个。三个仓库均没有发布的 tag/release 或 PR 补丁。原先本地只有浅克隆，本轮已取回历史；没有改动 vendor 的已跟踪文件，也没有处理服务器环境。

## 已恢复的 Gandalf 源码

从 [官方 master 提交 24fe2e1](https://github.com/Gandalf401/Gandalf/tree/24fe2e175e9c7a5692718a8a1431bfc4a6cacffc) 恢复 **288 个缺失 Python 文件（318,569 字节）**：算子支持、三个框架的解释器、基础类、训练/测试代码、指标和优化器实现，以及 `jittorsummary` 核心源码。`tf_expansion/bottleneck.py` 已在其中。

文件位于忽略的 `baselines/recovered/gandalf/`，由 [recovery.lock.json](recovery.lock.json) 逐文件锁定来源提交、大小和 SHA256。可以在另一台机器重复执行：

```bash
python3 -m baselines fetch --tool gandalf
python3 -m baselines recover --tool gandalf
python3 -m baselines doctor
```

恢复器只补缺失文件，拒绝覆盖现有源码或哈希不符的恢复文件。正式工作副本会自动叠加这些文件，并保存 `source_recovery.json`。默认分支的 DQN、数据集选择和现有实现保持原样；没有取用作者的历史模型权重。

这是可追溯的 main + master 源码组合，不是原论文单一版本。两个分支共有的 `src/model_json.py`、`src/interpreter/jittor_model.py` 和 `trials/dqn/dqn.py` 有差异，本次没有替换它们。尤其 master 的 DQN 改动涉及数据集、DQN/DDQN 和 Jittor，不能无说明整分支替换。

全部 288 个恢复文件通过语法解析。合成工作副本的 329 个 Python 文件中，检查到的绝对本地模块导入仅剩两处 `preliminary_trials.env.cnn` 缺失，分别来自 DQN 和随机选择入口。该检查不能证明动态导入、运行时接口或框架兼容性。见 [静态检查记录](reports/recovery/gandalf_static_check.json)。

**仍缺 `CNNEnvironment`。** 遍历两个分支所有提交，没有找到类定义。历史里的 `preliminary_trials/dqn/cnn.py` / `trials/dqn/cnn.py` 仅是 34 行模型训练示例，不是该类，未用它冒充缺失环境。需要作者提供环境的状态/动作、reward、模型生成、训练/比较与池管理实现，以及对应 MR 流程。`jittorsummary` 已恢复为本地源码；Jittor 运行时留到服务器处理。

## DLLens 的追溯结论

以下文件未在官方全部可达历史中出现：

- `codes/logger/logger.py`
- `codes/catcher/constraint_catcher_from_error.py`
- `codes/catcher/type_catcher_from_doc.py`
- `codes/mutation/input_mutator.py`
- `utils/static_analysis_utils.py`

也未发现 `SampleConstraintCatcher` 的类定义或 `sample_input_prob` 的赋值。`MainTester`、`ConstraintSolver`、`Tensor` 的类文件虽已发布，但生成器缺少对应绑定，补几条 import 仍不能跑通完整方法。

[官方 issue #1](https://github.com/maybeLee/DLLens/issues/1) 中，作者于 2025-04-02 说明当时只上传了核心代码，其余代码仍在整理；截至本次查询的公开 HEAD，缺失仍存在。issue 关闭不代表文件已补上。没有用其他项目同名文件或临时 stub 替代这些算法模块。

## MirrorFuzz 的公开生成链

历史语料、标注结果与消费者所需语义缓存均未在 12 个提交中出现。官方源码已经包含以下步骤，已整理成可独立准备的工作副本：

| 步骤 | 官方入口 | 输入 → 输出 / 当前边界 |
|---|---|---|
| 抓取 issue | `ExtractIssues/crawler_all_issues.py` | GitHub → `issues/origin/{framework}`；原脚本写死日期、重试无限、1000 条窗口未显式按日期排序，未作为可靠快照入口自动启动 |
| 筛选代码 | `ExtractIssues/get_crash_code_filter.py` | origin → `issues/filter/{framework}`；原 `check_code` 实际执行代码片段，需服务器框架运行时；当前未运行 |
| 补充 Colab | `ExtractIssues/get_code_colab.py` | notebook → filter；链接内容可变且可能失效，需要单独冻结，当前未自动运行 |
| LLM 标注 | `IdentifyAPIs/identify_api_llm.py` | filter → `result/{framework}/{profile}`；保留官方 prompt，接入共享客户端和 usage 账本 |
| API 名称定位 | `IdentifyAPIs/locate_api.py` | annotation + 官方 API CSV → `{profile}-leven-tf-relocate`；使用官方 Levenshtein/TF-IDF 权重 |
| 旧版两两评分 | `APIsMatcher/ApisMatcher.py` | API metadata + BGE-M3 → `{source}_{target}` 目录；该输出不兼容主程序所需缓存 |

准备工作副本不会访问 GitHub、LLM 或下载 embedding 模型：

```bash
python3 -m baselines.mirror_data prepare --output baselines/work/mirror-data
```

工作目录保存 `pipeline.json`、来源/修改后文件哈希、`preprocessing.patch`、实验配置。使用 `PYTHONPATH` 同时兼容上游的 `src.utils` 导入与共享 LLM helper；明确创建输出和日志目录；将 annotation profile 与 fuzzing 的 `similarity_algorithm=both` 分开，避免定位脚本无匹配分支。

后续服务器配置准备完成后，以**同一个配置文件**重新 prepare，导入冻结的输入，再运行对应步骤：

```bash
python3 -m baselines.mirror_data --config baselines/configs/server.local.json prepare --output baselines/work/mirror-data-server
# 放入已有 JSON：work/MirrorFuzz/src/ExtractIssues/issues/origin/{pytorch,tensorflow}/
python3 -m baselines.mirror_data --config baselines/configs/server.local.json run-step --output baselines/work/mirror-data-server --step filter
python3 -m baselines.mirror_data --config baselines/configs/server.local.json run-step --output baselines/work/mirror-data-server --step annotate
python3 -m baselines.mirror_data --config baselines/configs/server.local.json run-step --output baselines/work/mirror-data-server --step relocate
```

输入缺失、配置改变、源码哈希改变、issue 创建日期超过 `evaluation.historical_bug_cutoff` 都会拒绝执行。每个显式步骤有独立进程组超时、输入/输出哈希与执行日志；LLM 步骤使用统一用量账本。这个超时是逐步骤预算，尚不是覆盖所有预处理和 fuzzing 的端到端总预算。新抓取的 issue 即使创建时间早于截止日，其正文仍可能被之后修改；需要记录获取时间和原始快照，不能称为论文历史数据。

本次仅用两个合成输入运行了官方 `locate_api.py`，正确定位到 `torch.nn.functional.relu` 和 `tf.math.abs`，见 [离线检查](reports/recovery/mirror_relocation_smoke.json)。没有用合成输入填充实验语料。

### 语义缓存仍无法忠实重建的原因

[官方生成器](https://github.com/MirrorFuzz/MirrorFuzz/blob/cf7e2d88c09d3691037e58cab0a71e85e3b53b74/MirrorFuzz/src/APIsMatcher/ApisMatcher.py) 与 [主程序消费者](https://github.com/MirrorFuzz/MirrorFuzz/blob/cf7e2d88c09d3691037e58cab0a71e85e3b53b74/MirrorFuzz/src/APIsMatcher/Mather.py) 的数据契约不同：

- 生成器拼接 API 的全部 metadata，输出五种嵌套评分到 `results/{source}_{target}/{api}.json`，末尾还有空对象哨兵。
- 消费者分别读取 `results/{source}_name/{target}`、`_para`、`_desc` 中 `{API, similarity}` 格式的标量分数。
- 生成器只遍历无序跨框架组合；消费者还需要反向和同框架评分。
- 消费者依赖 `results/target_filtered.json`（`name/params/desc`），仓库未提供该文件、筛选规则或构建脚本。Crawler metadata 的 `api_name/parameters/api_description` 不能未经依据便视为相同的筛选结果。

因此只提供显式的 `legacy-pairwise-cache` 步骤保留官方旧生成流程，**不把它导入正式 baseline**；必须配置本地 BGE-M3 路径，默认不执行。完整缓存仍需作者的字段级生成器/规则、模型 revision、筛选 API 表或原始缓存。主程序还写死原 Qwen2 标注目录，新 profile 需要在最终语料导入时显式适配，当前未伪装成该历史目录。

## 证据与剩余交付

官方 refs、提交、issue、release 和 PR 查询记录位于 [recovery 报告目录](reports/recovery/)；[源码锁](recovery.lock.json) 可复核每个恢复文件。`doctor` 已识别已恢复的 Gandalf 模块，并细化 MirrorFuzz 的具体缓存缺口，避免只创建空 `results/` 就通过。

本轮完成 34 项自动测试，涵盖精确恢复、重复恢复、拒绝覆盖/哈希损坏、输入截止日期及准备后源码变更检查，见 [验证记录](reports/recovery/verification.json)。预处理每次执行写入独立 `executions/` 子目录，保留输入、输出哈希及日志；LLM 账本用量明确标为累计值。

仍需向作者获取：DLLens 上述缺失模块及完整生成器绑定；Gandalf `CNNEnvironment` 及配套实现；MirrorFuzz 冻结 issue/Colab/标注数据、`target_filtered.json` 和字段级缓存构建规则。服务器安装、真实模型调用、正式 baseline 运行和公平排名均未在本轮开展。
