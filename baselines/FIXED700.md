# PT→TF 固定源输入补充实验

新克隆的仓库先按 [分发说明](DISTRIBUTION.md) 获取并校验所需证据包，再运行离线 replay/verify；Git 不保存五个大型归档，资产是否可下载以 `release_assets.json` 的发布状态为准。保留绝对路径的历史审核脚本不能在换机器后直接当作可移植验证入口。

本轮对齐 CRAFT 于 2026-12-03 发布的实验目录，固定提交为 `1c1c5349edcad9910c15ea9e2511880324ad278d`。该方向从 988 个候选中得到 700 个源端可执行样例，覆盖 350 个 PyTorch API。`experiments/data/pytorch/` 中的 case ID、数组、参数、模块状态及源程序逐文件验证 SHA256；不改用早期的 494 条候选，也不因为某 baseline 不支持而缩小分母。

新增实验的目标是**固定源测试的迁移能力**。它不测原论文完整 fuzzing 的 bug 发现率、覆盖率或生成吞吐量。这里的 DLLens、MirrorFuzz 明确命名为 fixed-source adaptation；Gandalf 使用新发布的 native interpreter adaptation。不能把这些行标成原论文端到端复现。

| 项目 | 本次实现 | 与原方法/历史实验的区别 |
| --- | --- | --- |
| Gandalf | 原样运行新发布的 PT→TF 绑定器；从官方历史提交 `24fe2e1` 恢复 353 个锁定文件，并按发布工具应用 TF/PT CPU 兼容修改 | 不运行缺失的 CNNEnvironment 或完整 DQN；无 LLM；不扩充算子映射以提升结果 |
| DLLens | 读取官方 counterpart prompt，构造当前冻结调用的 `pytorch_call`/`tensorflow_call`，动态执行并在失败或数值不一致时反馈一次 | 一例一个 counterpart；首轮一个候选，最多一次反馈；原方法三候选、输入生成/变异、多轮搜索、CFG 约束 fuzzing 不在本任务范围内 |
| MirrorFuzz | 固定官方 `Mather.py` 的 TF-IDF+BGE 三字段评分及 OS/PS 排序，取最高 OS 目标，依据源样例生成目标，执行异常时修复一次 | 缺失的历史 crash 语料替换为同一批固定源样例；原 crash 优先级及变异不参与此任务；迁移 prompt 为本地适配，并非原 crash prompt 原样复用 |
| MirrorFuzz 缓存 | BGE-M3 固定 revision `5617a9f61b028005a4858fdac845db406aefb181`；本地三字段 dense cosine；末段名称、512 token、CPU FP32 | 自行重建的缓存；metadata 来自与新 CrossProbe 相同的 runtime documentation collector，不是作者未发布的 target_filtered 快照 |

协议见 [fixed700.json](configs/fixed700.json)。三项使用 TensorFlow 2.20.0、Torch 2.7.1、NumPy 1.26.4、Keras 3.10.0 的隔离 CPU 环境；本机是 macOS ARM64，上游历史结果的硬件/操作系统不能视为完全相同。完整依赖锁见 [requirements.local.lock.txt](reports/fixed700/requirements.local.lock.txt)。embedding 使用单独环境，其实际包版本和权重哈希写入 cache manifest，不冒充目标执行环境。

DLLens、MirrorFuzz 使用 `qwen-plus-2025-12-01`，temperature=0、enable_thinking=false、max_tokens=4096；不设置 top_p，沿用新实验调用方式。HTTP 429 最多重试一次，其他不确定请求不自动重放。每个模型响应保存 request hash、实际模型、usage、正文及耗时，凭证只来自环境变量或被忽略的本机文件。响应模型变化、服务端返回 thinking 或缺失 usage 时停止，不能静默更换模型。

请求数统计客户端发起尝试，返回 200 的响应数另记；对于 read timeout/TLS EOF，无法确定服务端是否收到或完成请求，token 保持未知。因此请求尝试数不能直接当作成功生成数或计费次数。

S_first 是每例首次生成的执行成功数，S 是最多一次反馈后保留的可执行结果数。DLLens 的数值检查是其反馈信号，MirrorFuzz 的反馈只处理执行失败；所有数值一致计数均作为诊断，不能当 P。P 参考上游六维字段，按本轮冻结规范完成两份独立审核及必要裁决，模板随结果生成。未审核时 P=null。

2026-12-04 用户授权两位独立 agent 审核，规范见 [审核协议](reports/fixed700/intent_reviews/REVIEW_PROTOCOL.md)。结果标为 `independent_agent`，保留两份逐程序判断、理由、证据哈希和必要裁决，不称为人工金标准或严格盲审。DLLens 的 70 个首轮已成功但最终代码不同的样例，额外审核首轮；同一 case 的同一程序可在两阶段引用同一判断。uncertain 不计入 preserved，但也不当作已经证明 changed。历史 CRAFT 等 P 未按本轮重审，来源差异须保留。

运行中发现冻结 v1 实现的一项偏差：DLLens 用 `agrees is not True` 决定反馈，因而把比较不可用的 `None` 也当作需要修复，并在反馈文字中误称为输出不同。逐例影响在 `oracle_availability_audit.json` 中保留；这些样例首轮已可执行，S_first 和 S 不变，但额外调用量及最终代码选择可能变化。未在运行中改动代码或重跑这些样例。不得把该条件描述为严格的“仅数值不一致时反馈”；以后使用新协议时应将未知比较与不一致分开处理。

本机额外重放了全部 700 个 PyTorch 源程序，700/700 均执行成功。695 个与存档数值一致，4 个没有可比较的存档输出（两个 `torch.conj`、两个 `torch.use_deterministic_algorithms`），1 个 `torch.empty_strided` 的未初始化内存值不同。这是源端环境核查，不改变分母，也不生成目标端 P 标签。见 [源端重放证据](reports/fixed700/source_replay/README.md)。

MirrorFuzz 的 OS/PS 本来寻找适合迁移 bug 触发条件的相似 API，不保证最高分项是语义等价 counterpart。本轮 top-1 选择是明确冻结的适配假设，**只能解释为该检索/迁移适配的测量**，不能根据其低 S 宣称原论文 MirrorFuzz 不如 CRAFT。完整候选分数保存在 mirror_mapping.json，原历史 crash 语料和优先级/变异活动的缺口仍未被此实验替代。

DLLens 适配器同样接收队列中的 nn.Module 构造、状态和前向调用。官方 `load_apis` 会过滤大写类名（tf.raw_ops 除外），因此这里的模块迁移能力属于本地适配扩展，不能声称原版 DLLens 已原生支持这些测试。按源 API 名称进行的范围审计保存在 [source_scope_audit.json](reports/fixed700/source_scope_audit.json)，不据此修改本轮已冻结的分母或结果。

另外从固定提交抽取并原样执行官方 `load_apis` 及四个纯辅助函数，避开缺失的 logger/生成器导入，得到其实际发现范围：覆盖本队列 573/700 例。报告另列该源端门禁下的 S_first/S（范围之外记不支持，分母仍为 700），标明这是同次运行的范围投影，而非重跑或原版完整 fuzzing。没有按目标成功率选取范围。

**公平性边界：**相同 case、输入、框架版本、LLM 快照和执行判定已经落实。当前已发表 CRAFT/CrossProbe 等是历史数据；CRAFT 原始轮与额外针对 210 个失败样例的修复轮分别列出。原始总 token、所有生成候选与适配成本没有完整公开，因此当前对照表不宣称严格等 token/等费用或等总时间，不做显著性排名。若要这类结论，应把 CRAFT 和所有方法按新固定预算一起重跑，而不能从 S 推断成本公平。

从仓库根目录运行：

```sh
uv venv baselines/.venv-fixed700 --python python3.10
uv pip install --python baselines/.venv-fixed700/bin/python -r experiments/code/gandalf/requirements.txt torch==2.7.1 torchvision==0.22.1
baselines/.venv-fixed700/bin/python -m experiments.code.crossprobe.tools.prepare docs --direction pytorch2tensorflow --output baselines/work/fixed700/runtime_docs.json

# Gandalf：下载/恢复官方锁定源码后运行。
baselines/.venv-fixed700/bin/python experiments/code/gandalf/tools/fetch_upstream.py --output-dir baselines/work/fixed700/gandalf
baselines/.venv-fixed700/bin/python experiments/code/gandalf/tools/run.py migration --direction pytorch2tensorflow --upstream-dir baselines/work/fixed700/gandalf/engine --output-dir baselines/runs/fixed700-20261203/gandalf

# DLLens：在启动进程中设置 DASHSCOPE_API_KEY，或使用 --key-file 指定本机忽略文件。
baselines/.venv-fixed700/bin/python -m baselines.fixed700 run --method dllens --output baselines/runs/fixed700-20261203/dllens

# MirrorFuzz：先冻结 metadata，再用已下载的 BGE-M3 构建真实缓存。
baselines/.venv-fixed700/bin/python -m baselines.fixed700 catalog --docs baselines/work/fixed700/runtime_docs.json --output baselines/work/fixed700/mirror
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false baselines/.venv-common-local/bin/python -m baselines.mirror_cache build --backend transformers-cls --model-path baselines/work/bge-m3/5617a9f61b028005a4858fdac845db406aefb181 --model-revision 5617a9f61b028005a4858fdac845db406aefb181 --catalog baselines/work/fixed700/mirror/catalog.json --device cpu --name-policy leaf --batch-size 4 --max-length 512 --output baselines/work/fixed700/mirror/cache
baselines/.venv-common-local/bin/python -m baselines.fixed700 match --cache baselines/work/fixed700/mirror/cache --output baselines/work/fixed700/mirror/matches
baselines/.venv-fixed700/bin/python -m baselines.fixed700 run --method mirrorfuzz --mapping baselines/work/fixed700/mirror/matches/mapping.json --output baselines/runs/fixed700-20261203/mirrorfuzz
```

重复 run 命令可以继续未完成项，已完成请求和终态不能因结果不理想而重发；输入、代码、协议、文档或 mapping 改变时拒绝复用目录。`--max-cases` 只限制这次处理多少个未完成项，不改变分母。工作目录和凭证被忽略，公开结果在 `experiments/craft_vs_{gandalf,dllens,mirrorfuzz}/pytorch2tensorflow/results/`。

如果请求发生 read timeout，先确认 worker 已退出，保留原 dispatched 记录及异常日志，再用 `python -m baselines.fixed700_reconcile --run ... --case-id ... --evidence '实际异常日志位置'` 关闭该例。不重发可能已收费的请求；若此前已有可执行首轮结果则保留它，否则单列 generation_transport_timeout，不能写成框架失败。导出时计入该请求，usage 标未知，已知 token 仅为下界。该运维处理不改变冻结的生成器或提示。

MirrorFuzz 运行到 420 例时还出现了一次 worker 级 `SSLEOFError`，5 个并发请求未保存响应。保留原日志，核实公共 endpoint 的 TLS 校验正常后，用 `worker_tls_eof` reconciliation 关闭这 5 例，再继续未发送项。每个未回复请求的具体异常无法从单条 worker traceback 推定，记录为未知；没有生成目标时状态为 `generation_transport_error`。运维监督器仅增加这一 EOF 处理，不绕过证书验证，也不重发旧请求。`fixed700.py`、模型配置、prompt 与 campaign 哈希保持不变。

用户随后在 530 个终态处中断；12 月 4 日授权续跑时，3 个未返回请求以 `user_interruption` 关闭并保留未知用量。另一例已经返回代码，子进程也留下输出，但缺少父进程完整退出记录，因此先把原执行目录保存为 `interrupted_target_before_resume`，再执行字节相同的已返回代码，不重新请求该次生成。`resume_note.json` 记录此恢复过程，不能将用户中断解释为算法语义失败。

完整运行的结果目录另附 `evidence.tar.gz`、`evidence_manifest.json` 和校验结果。证据包保存原始请求/响应、程序或原生绑定、终态、执行轨迹及输出，省略已经公开的重复源 fixture 和进程锁；文件中的原始绝对路径保留，通过 manifest 的 `original_path` 映射到包内成员。导出器不改写原始 summary，用单独发布的 summary 补充超时请求用量记账。

```sh
python -m baselines.fixed700_report --method dllens --run baselines/runs/fixed700-20261203/dllens
python -m baselines.fixed700_evidence pack --run baselines/runs/fixed700-20261203/dllens --output experiments/craft_vs_dllens/pytorch2tensorflow/results
python -m baselines.fixed700_evidence verify --output experiments/craft_vs_dllens/pytorch2tensorflow/results
```

已发表证据中的单个生成目标可以离线重放，不调用 LLM，也不需要密钥。仍读取同一个公开源 fixture，并把新执行记录写入新目录；不能用新重放结果覆盖本次汇总。Gandalf 可用其发布入口的 `--case-id` 在独立目录重放原生绑定。

```sh
baselines/.venv-fixed700/bin/python -m baselines.fixed700_replay --method dllens --case-id pttf-59c51f37e33b8f50 --output baselines/work/replay_abs
# MirrorFuzz 使用相同入口，将 --method 改为 mirrorfuzz；可用 --attempt 1 检查首轮。
```

实际使用的 runtime documentation、MirrorFuzz catalog/scope、匹配结果及哈希保存在 [预处理证据目录](reports/fixed700/)，可用它们重建缓存。BGE 模型权重和 5,101,248 个派生分数留在忽略的工作目录，不把权重加入仓库。

完成生成后，按以下顺序更新审核和统一报告。两位审查者分别写自己的 JSONL，材料生成器和汇总器不自动生成语义标签。`--apply` 在审核不足或分歧未裁决时拒绝发布完整 P。已经应用审核的结果目录不会被原始导出器覆盖；刷新对照表使用不带 `--method` 的报告命令。

```sh
python -m baselines.fixed700_review_materials
# 两位已授权审查者独立完成 reviewer_A.jsonl / reviewer_B.jsonl；需要时另存 adjudications.jsonl。
python -m baselines.fixed700_review_finalize
python -m baselines.fixed700_review_finalize --apply
python -m baselines.fixed700_report
# 完整审核后打包引用的全部源/目标、框架源码、探针及审核新旧版本。
python -m baselines.fixed700_review_evidence
```

审查者独立复核自己的记录时，原始 JSONL 保持不变；`reviewer_A_supplements.jsonl` / `reviewer_B_supplements.jsonl` 保存新版、修改理由和旧版规范化 JSON 的 SHA256。汇总器核对身份和旧版哈希后采用新版，并在发布记录中保留被替代的原判断。父 agent 的分歧裁决另存，身份包含本地适配实现参与者，不能声称是与实现无关的裁决者。完整证据包位于 `reports/fixed700/intent_reviews/evidence_bundle/`，通过 `original_path` 映射可在另一台机器逐文件复核。

服务器选型、环境及公平预算要求见 [服务器说明](SERVER_FIXED700.md)。本轮本机活动保持原环境完成，后续 Linux 统一实验使用新 campaign。

官方依据：[CRAFT 新实验](https://github.com/SSCT-Lab/craft/tree/1c1c5349edcad9910c15ea9e2511880324ad278d/experiments)、[Qwen 快照](https://help.aliyun.com/zh/model-studio/qwen-plus)、[OpenAI 兼容接口](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions)。接口文档确认旧 DashScope 域名仍有效，直接 HTTP 调用时 enable_thinking 放在 body 顶层。连通性探测单列，不计入 baseline S 或正式生成用量。

## 2026-12-09 输出审核修订

当前 P 应通过 `python -m baselines.output_policy_review --apply` 重建，再运行对应 fixed*_report 和 directional_report。[统一输出协议及逐例复审](reports/output_policy_20261209/README.md)计入原实验中已执行的逆布局恢复，并定义有限的输出表示等价。原生成、原审核材料/判断、原证据压缩包保持原版本，不需要重新打包覆盖它们；本轮新增审核通过 Git 文件及证据哈希单独分发。历史 CRAFT P 未全量重审，不能声称审核质量和总预算已严格一致。
