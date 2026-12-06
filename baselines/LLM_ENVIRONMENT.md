# LLM 使用与环境补齐（2026-11-17）

本轮补齐调用与环境能力，三个 baseline 的算法源码/数据阻塞仍存在。没有运行正式 fuzzing 或调用付费 LLM。

## 已实施

`baselines/llm.py` 提供共享 Chat Completions 客户端：统一模型、API base URL、环境变量认证、temperature、top_p、输出长度、请求超时和有限重试。服务必须支持配置指定的输出长度参数及原方法的 `n`；真实服务兼容性仍待验证。

- CRAFT：PT→TF、TF→PT 迁移入口及 PT→TF 串行/并发 fuzzing 可启用共享客户端。controlled 模式绕过缺少 `component.migration.migrate_generate_tests` 的导入问题；未启用则保持原调用路径。另修复 TF→PT 文件原有两处缩进错误，未改变 prompt 内容。
- DLLens：只在工作副本替换 transport，保留 prompt、调用次序、候选数 `n` 和原有 `len(text)/4 > 2500` 拒绝规则；移除旧 SDK 调用依赖与无限递归重试。该长度启发式不参与费用统计。完整合成流程仍缺源码。
- MirrorFuzz：工作副本的 `query_llm` 保持 `(response, elapsed, status)` 接口，使用统一 endpoint/认证/参数；controlled 模式不再以原配置的 IP/port 决定地址。
- Gandalf：原方法不使用 LLM，没有额外加入 LLM 功能。

逐请求记录有效参数、请求/响应哈希、模型、耗时、HTTP 状态及 provider usage。日志不包含 API key 或 prompt 正文。重启继续计数，改变模型/配置或混用工具会拒绝复用账本；文件锁避免并发绕过预算。预算停止不会被上游 `except Exception` 静默吞掉。

请求数在发送前限制；token/费用按响应结算，最后一笔可能越过阈值，后续请求停止。费用按用户提供的单价估算，不等于供应商账单；未配置单价显示 `null`。缺 usage、网络中断或 5xx 不当成免费请求；启用 token/费用限额时，无法确定用量会阻止继续调用。只对明确的 429 有限重试，重试也计入请求数。

上述自动重试规则约束共享传输层；CRAFT 等原方法的外层修复/重试循环仍保留，每次调用继续计入同一账本。评估 JSON/CSV 已加入请求数、已知 prompt/completion token、用量完整性、估算费用与停止原因；尚无正式运行数据，相关单元格保持空值。

## 公平性条件

这是 controlled-backbone（统一模型）实验，应与各工具原论文配置分别报告。统一实际模型版本、endpoint、采样参数、服务端 chat template、并发和时间预算；保留各方法自己的 prompt、步骤、候选数量。Gandalf 参与共同时间预算，LLM 成本为不适用。

模板的温度 0.1、top_p 1、2048 输出 token、200 次请求只是起始配置。应在独立开发集合确定正式参数，不应看过评估结果后单独调优某方法。相同请求数不等于相同 token/费用，需要一起报告；本地推理服务的 GPU 也应计入资源说明。

同一工具同一轮的迁移、fuzzing、修复和重试共享账本。DLLens 合成/约束提取、MirrorFuzz 历史数据标注及 embedding 预处理仍需分别追踪，并计入端到端成本；当前客户端接入不能替代缺失阶段的集成。

## 配置

复制 `configs/server.template.json` 为 `configs/server.local.json`，填写 `llm.model`、`llm.base_url`、单价和预算。base URL 截止 API 版本路径，例如 `http://127.0.0.1:8000/v1`，客户端追加 `/chat/completions`。认证使用配置指定的 `CRAFT_BASELINE_API_KEY` 环境变量；无认证本地服务可设 `auth_required=false`。

```bash
# 不访问远端 LLM，只检查配置与安装包。
python3 -m baselines --config baselines/configs/server.local.json env

# CRAFT 同一轮的迁移与 fuzzing 共享日志，路径使用绝对路径。
export CRAFT_BASELINE_CONFIG="$PWD/baselines/configs/server.local.json"
export CRAFT_BASELINE_LLM_LOG="$PWD/baselines/runs/craft-seed42/llm_events.jsonl"
# 然后使用对应 CRAFT 环境运行已有迁移/fuzzing 命令。
```

`python -m baselines run` 启动的 DLLens/MirrorFuzz 工作副本自动获得上述变量。vendor 不变。CRAFT 的输出目录、种子、scope 与端到端预算仍需后续统一；启用共享 LLM 不代表这些控制已经完成。

## 依赖

`environments/` 保存依赖输入，`environments/locks/` 保存 Linux x86_64 / Python 3.10 的版本及包哈希：

| 环境 | 已完成求解 | 仍需条件 |
|---|---|---|
| CRAFT | 85 个包 | 服务器安装；PT→TF 的 MongoDB 与 FreeFuzz 数据 |
| DLLens | 92 个包 | tree-sitter 0.20.1 源码编译；缺失内部源码 |
| MirrorFuzz controller | 15 个包 | 框架解释器、LLM 服务、历史数据、BGE-M3 及缓存 |
| Gandalf | 仅部分依赖清单 | CNNEnvironment 与配套 Jittor 运行时；jittorsummary 源码已从官方 master 恢复 |

共同框架候选沿用 DLLens 发布依赖中的 Torch 2.1.0、TensorFlow 2.10.0、NumPy 1.26.2，**不代表 CRAFT 投稿实验版本**。选定服务器版本后需统一调整约束并重新求解。CPU 模式指设备选择，PyPI Torch wheel 可能仍包含 CUDA 依赖。

```bash
uv venv --python 3.10 baselines/.venv-craft
uv pip sync --python baselines/.venv-craft/bin/python --require-hashes baselines/environments/locks/craft-linux-py310.txt
uv venv --python 3.10 baselines/.venv-dllens
uv pip sync --python baselines/.venv-dllens/bin/python --require-hashes baselines/environments/locks/dllens-linux-py310.txt
uv venv --python 3.10 baselines/.venv-mirrorfuzz
uv pip sync --python baselines/.venv-mirrorfuzz/bin/python --require-hashes baselines/environments/locks/mirrorfuzz-controller-linux-py310.txt
```

DLLens 需 C/C++ 编译器和 Python headers；Graphviz 图输出可能还需系统 `dot`。安装后填入各 Python 绝对路径，再执行 `env` 和 `probe`。锁文件流程参考 [uv 官方文档](https://docs.astral.sh/uv/pip/compile/)；求解成功不证明二进制或端到端兼容。

本机另建 `.venv-common-local` 复用已有框架，仅安装缺失轻量依赖，主 Python 环境未改。CRAFT 四个入口均已通过导入；DLLens/MirrorFuzz 清单中的包可找到；Gandalf 仍缺两项运行时。见 [本机环境检查](reports/environment_local_smoke.json)、[CRAFT 导入检查](reports/craft_import_smoke.json)。该环境不是正式 Linux 环境。

仍需提供真实模型版本、地址、认证、单价和服务端配置；验证服务器框架/硬件；补齐 MongoDB 数据、DLLens/Gandalf 源码、MirrorFuzz 历史 bug/匹配缓存及 embedding 模型 revision。当前 LLM 测试只使用本地 HTTP fixture，不是实际模型可用性的证明。

最终 28 项自动测试通过，包含上游 transport 补丁、预算并发、异常响应与评估空值语义，见 [验证记录](reports/llm_environment_verification.json)。MirrorFuzz 完整工作副本通过 controlled 补丁后的导入检查，见 [工作副本检查](reports/controlled_staging_check.json)。

后续官方历史追溯已补回 Gandalf 的 288 个源码文件，并接入 MirrorFuzz 预处理入口；上述 28 项记录保留为本阶段验证。最新状态见 [源码恢复说明](ARTIFACT_RECOVERY.md)。

2026-11-18：新增独立论文核心组件及 MirrorFuzz 字段缓存流程，见 [实现差异](REIMPLEMENTATION.md)。缓存命令强制本地 BGE-M3 路径、revision、device、名称字段策略，记录权重 SHA256 与依赖版本；本机已用 Transformers 和真实 BGE-M3 权重完成候选缓存，正式服务器环境留待后续。该 CPU 计算与 chat LLM 请求分别记账。DLLens/Gandalf 仍不是完整可运行的复现。
