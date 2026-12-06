# 论文依据的本地补全（2026-11-18）

2026-12-03 更新：下述为 11 月阶段的组件验证记录。新发布的 CRAFT 固定源输入实验已提供 Gandalf 原生算子适配器及 PT→TF 的 700 例冻结数据；本轮新增的迁移适配、运行结果和公平性边界见 [FIXED700.md](FIXED700.md)。旧的“没有新实验数值”结论仅适用于当时的完整 fuzzing 复现，不覆盖本轮固定源迁移结果。

本轮新增的是可独立验证的算法组件和 MirrorFuzz 字段级缓存生成流程，不是作者缺失代码的原件。官方 checkout、从历史提交恢复的源码、我们按论文实现的代码分别保留。DLLens/Gandalf 仍没有完整可运行的 baseline；MirrorFuzz 已生成候选范围的真实模型缓存，正式实验仍缺冻结的历史 issue 数据、范围审核及服务器验证。没有产生新 baseline 实验数值。

## 本机真实输入与模型验证

| 工具 | 验证对象与结果 | 自行实现及假设 |
|---|---|---|
| MirrorFuzz | 对 274 个 PT 和 258 个 TF API 完成三字段计算，共 849072 个分数。官方 Mather 对两侧 abs 各运行同框架和跨框架匹配，两个跨框架方向的 operation 第一名互相对应。| 使用官方 BGE-M3 提交 `5617a9f61b028005a4858fdac845db406aefb181`。本地 Transformers 后端读取最后一层首 token 向量，沿用构建器的归一化余弦。CPU FP32，名称取末段，空字段得零，长度上限 512，batch 4。正式范围仍需独立审核。|
| DLLens | 在作者 RQ1 artifact 预先选取六组一元数学算子以及 stack、concat，覆盖 14 份 counterpart 文件。28 组输入共 215 条记录均成功调用源和目标 wrapper，形状、dtype 和数值通过模板判定。 | 本地解释简单赋值和单次原生调用的 wrapper，保留默认参数、参数转发与源框架 dtype 推断。142 条记录的随机值按 `RandomState(seed + index)` 重新生成，余下为字面量。两份输入字段之间可能重复。逐组全部源输入验证成功才生成共同属性约束。|
| Gandalf | 官方 PyTorch、TF ResNet18 图各含 55 个算子和 8 条残差连接。在 224×224×3 的零输入和固定种子正态输入上完成 CPU 前向计算，对齐 38 个带权重层、110 个变量，两次最大绝对差均为 2.33×10⁻¹⁰。 | main 提供图与网络类，历史 master 提供算子、残差投影与 padding 等实现。本地工作副本改为按图加载工厂，移除这些模块的 Jittor 导入。由 PyTorch 初始化权重，转换卷积核、矩阵轴序、布局并复制 BN 状态。仅评估推理阶段，种子 17。|

三项均为组件验证。DLLens 的 215 条记录不进入新生成测试数，Gandalf 示例不进入 DQN 生成模型数，MirrorFuzz 候选缓存保留独立身份。检查结果只进入比较报告的组件验证部分。当前源码、输入与输出证据见 [MirrorFuzz](reports/reimplementation/mirror_real_cache.json)、[DLLens](reports/reimplementation/dllens_sample_replay.json)、[Gandalf](reports/reimplementation/gandalf_example_replay.json)。

在仓库根目录重做本机检查可运行以下命令，结果写入指定目录。默认读取已保存的候选缓存，在新机器上先按下一条命令重建。每项也可单独选 `--tool mirrorfuzz|dllens|gandalf`。

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' baselines/.venv-common-local/bin/python -m baselines check-components --seed 17 --output baselines/work/recheck
```

复算本次候选缓存的命令如下。模型目录需包含固定提交的权重、config、tokenizer 和 sentencepiece 文件，证据文件记录每个文件的 SHA256。已生成的模型和缓存位于忽略的 `baselines/work/`。本次首次构建 CLI 实测 140.66 秒，包含模型文件哈希、加载、编码与写盘。下载、语料准备和官方匹配检查另计。每次构建的模型加载及缓存构建阶段分别记入 manifest。

```bash
revision=5617a9f61b028005a4858fdac845db406aefb181
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  baselines/.venv-common-local/bin/python -m baselines.mirror_cache build \
  --backend transformers-cls --model-path "baselines/work/bge-m3/$revision" --model-revision "$revision" \
  --catalog baselines/reports/reimplementation/mirror_catalog.candidate.json \
  --device cpu --name-policy leaf --batch-size 4 --max-length 512 --output baselines/work/mirror-candidate-bge-m3
```

历史 issue 预处理在启动前检查 GitHub 唯一 ID、创建和最后更新时间，统一转换为 UTC。创建时间在截止日前、正文可能在截止日后编辑过的记录需要提供截止日当时的存档。这项保守筛选可能排除只有标签等元数据在后来变更的 issue，后续应报告排除数量。

本轮共通过 54 项自动测试，完整日志见 [local_replay_tests.log](reports/reimplementation/local_replay_tests.log)。

## 已实现及差异

| 部分 | 依据 | 本地实现 | 与完整原方法/官方源码的区别 |
|---|---|---|---|
| DLLens 属性约束 | [论文](https://arxiv.org/html/2406.07944v2) §3.3 | 从全部已验证输入提取共同 rank/dtype/shape/元素数及 Python 标量值约束；记录论文概率 0.3 | 直接接收物化 NumPy/Python 对象，未解析/执行 LLM 输入脚本，未接入原生成循环；0.3 是已知参数常量，不是已验证生效的运行设置 |
| DLLens 约束求解 | 同论文，路径约束及 Z3 求解 | 显式声明类型的 AST→Z3 子集；区分 sat/unsat/unknown/unsupported_model；整数、布尔、字符串及有理数模型 | 不使用 `eval`；仅常量 shape 下标及明确的属性、算术、逻辑、比较；除法/取模/调用/动态索引明确拒绝。返回结构化状态，不冒充官方 flat-dict 接口；自然边界和 shape×num_element 一致性需调用端显式提供 |
| DLLens 属性变异 | 同论文 §3.1.1 Table 3 | rank 0–5、维长 1–5、整数 −5…5、5 个浮点样本、布尔值、dtype 候选和元素数变异 | NumPy RNG、显式元素数上限、均匀采样、`resize` 重复种子值、同 dtype 家族转换均为本地选择；输出仅为候选，源 API 执行验证还由调用者负责 |
| Gandalf 奖励 | [论文](https://wangzhijie.me/assets/pubs/tosem23-gandalf.pdf) §4.3 Eq.3 | inconsistency: β·I·Ic；crash: γ·md；NaN/Inf: δ·md；参数必须显式提供 | 不猜测输出差异范数或 confidence 定义，不将普通异常/超时冒充崩溃；consistent=0 为本地约定，奖励不用于确认 bug 计数 |
| Gandalf 策略与环境核心 | 同论文 §4.1 Algorithm 1 | 显式 PR/action 顺序、可完成路径约束、ε 探索、其余 0.5 best/0.5 top-k、reset/step、重复完成序列惩罚 | 发布 Agent 使用 0.4/0.6，排序实现也不同。本地选择 one-hot 当前算子、均匀可行深度、完成序列作为 trap key；只实现顺序 CFG，不支持论文完整 DAG 组合，也未接入官方 DQN。真实模型/MR/执行后端是必需回调 |
| MirrorFuzz 语义缓存 | [论文](https://arxiv.org/html/2510.15690v1) III-B Eq.4 | name/params/description 分字段 BGE-M3 dense embedding cosine；两方向及框架内部全部有序组合 | 这是本地构建器，不是原始 target_filtered 或作者缓存。全名/末段名需显式选择，空字段余弦为 0，float64 归一化和点积、FP32 embedding、token 截断长度、device 与模型 revision 都被记录 |

实现位置：`reimplementations/dllens_core.py`、`reimplementations/gandalf_core.py`、`mirror_cache.py`。这些组件没有写入 `vendor/`，也没有自动覆盖官方缺失模块。

Gandalf 的 288 个恢复文件仍是官方历史 blob，单独由 `recovery.lock.json` 固定。它们不是本地重实现。当前官方 `main`/`master` 中重叠但不同的文件保留 main 版本；该组合仍需真实运行核验。

## 进一步检查发现的核心缺口

DLLens 不只是缺五个模块：公开 `ConstraintSolver` 也没有 `solve`、`validate_constraint`；生成器另外引用了未绑定的 `Boolean/Int/Float/String/NONE/LIST/InputConvertor`；`Tensor.use_sample_input` 没有完整初始化。`doctor` 新增检查上述绑定和求解器方法。完整 Python/C++ CFG 提取、异常约束的语义和过滤策略、容器/框架间输入转换、样本生成及原生结果导出仍缺，不能靠添加同名空类解决。

Gandalf 论文不足以唯一恢复原环境：缺少完整 PR 转移清单、84 个动作的有序映射、具体状态编码、模型参数策略、I/Ic 计算以及跨框架 MR 的实际执行集成。原 DQN 入口和后端的对应关系尚未验证。当前独立环境组件需要显式真实后端，不能把测试中的回调作为模型 baseline。

MirrorFuzz 已有 `ApisMatcher.py` 对拼接 metadata 计算多个模式的评分，输出布局也不同；它不能改名冒充三类字段缓存。本次保留官方 `Mather.py` 的评分组合、alpha=0.35、top-k=6 和阈值。其 OS 代码取两个字段均值再取最大值，论文公式与这处缩放有差异；本轮不同时改写消费者。消费者在 OS 已覆盖全部目标或 TF-IDF 词表为空时也可能失败，服务器 smoke 需覆盖这些情况，不能以单个缓存文件可读推断整个工具可运行。

## 缓存与数据的使用流程

本机已从 365 条共同出现的历史 API 名称记录整理候选范围：PyTorch 274 个唯一名称、TensorFlow 258 个。官方 PyTorch 元数据 6576 条中只有 4930 个唯一名称；选中范围没有字段冲突，完全相同的 name/params/desc 已去重。这里没有推断别名或筛选掉不利于某工具的 API。报告见 `reports/reimplementation/mirror_metadata_audit.json`。

`reports/reimplementation/mirror_scope.candidate.json` 和 `mirror_catalog.candidate.json` **仅为候选**。正式范围需完成语义审核并固定为另一份 `status: frozen` 的 scope 文件；保留共同 API 对应与审核证据。scope 中 `frameworks` 为两框架的明确名称列表。若有不同 metadata 记录共享名称，必须在 scope 的 `metadata_row_indices[framework][name]` 显式选定原始文件的零起始行号；catalog 记录源文件哈希及选中行。候选范围不允许直接生成正式缓存。

```bash
# 本机可运行：读取冻结范围和官方 metadata，生成新的 catalog。
python -m baselines.mirror_cache catalog \
  --scope /path/to/scope.frozen.json \
  --metadata-root baselines/vendor/mirrorfuzz/MirrorFuzz/src/CrawlerAPIs \
  --output /path/to/catalog.frozen.json

# 后续服务器执行：模型需提前取得；命令本身禁止联网下载。
# REVISION 填精确 40 位提交，不填写分支名。其来源声明和实际文件哈希分别记录。
python -m baselines.mirror_cache build \
  --catalog /path/to/catalog.frozen.json \
  --model-path /path/to/local/bge-m3 --model-revision REVISION \
  --device cuda:0 --name-policy leaf \
  --batch-size 12 --max-length 8192 \
  --output /path/to/new-cache

python -m baselines.mirror_cache validate \
  --output /path/to/new-cache --scope /path/to/scope.frozen.json
```

`--name-policy leaf` 是示例中的本地选择，须在实验前固定，可改为 `full` 做敏感性分析。BGE-M3 接口依据[模型官方说明](https://huggingface.co/BAAI/bge-m3)及[官方 embedder](https://github.com/FlagOpen/FlagEmbedding/blob/master/FlagEmbedding/inference/embedder/encoder_only/m3.py)。本机已通过 Transformers 加载固定提交的 BGE-M3 权重并计算候选缓存。服务器可显式选择 transformers-cls 或 FlagEmbedding，实际后端及包版本会写入 manifest。权重使用流式 SHA256，避免一次读入整个文件。

生成目录包含原样 catalog、归一化向量、`results/target_filtered.json`、全部 `results/{source}_{name,para,desc}/{target}/{sourceAPI}.json`、完成标志及逐文件哈希。只保留一行目标相似度计算的工作内存，预计评分数量在运行前受 `--max-scores` 检查。失败或中断没有完成 manifest，不能进入运行。默认上限 1000 万个评分；当前候选完整缓存已生成并验证 849072 个评分。

缓存验证后，在统一实验配置中设置：

```json
{
  "evaluation": {"scope_manifest": "/path/to/scope.frozen.json"},
  "tools": {
    "mirrorfuzz": {
      "implementation_profile": "paper_reimplementation_v1",
      "native_cache_dir": "/path/to/new-cache"
    }
  }
}
```

以上是应合并到完整模板的字段，不能单独作为完整配置运行。启动器校验完整缓存、scope 哈希、生成器版本、每个目标行与数值范围，复制到工作副本，并将该副本的两份 API CSV 限定为同一 catalog。合成向量的 fixture 缓存明确拒绝进入 baseline。此过滤仅覆盖 API 起始列表和匹配候选，不能证明 LLM 生成程序及历史 issue 内部调用都未越界，后续仍需逐例 scope 证据。

历史 issue 的采集/过滤/LLM 标注/API 定位继续使用 `baselines.mirror_data`，输入快照及历史 bug 截止日期仍须补齐。新缓存不能替代 bug 语料；也不是作者原实验数据。真实 embedding、数据标注及筛选成本要进入端到端预算，当前 manifest 的构建耗时还不包含 CLI 模型加载和之前的数据准备，不能直接当总成本。

## 比较约束与验收边界

- 配置默认仍为 `implementation_profile: upstream`。本地重实现必须显式选择；DLLens/Gandalf 的该 profile 被标为 `component_only` 并禁止启动原生入口，直到完整适配有执行证据。
- 新 `run.json` 保存来源、实现 profile、代码摘要、Gandalf 恢复锁或 MirrorFuzz cache manifest 摘要；CSV/JSON/Markdown 报告显示实现身份。旧运行没有身份记录时写 `legacy_unrecorded`，不使用当前代码反推历史身份。正式发表时将本地重实现作为单独行，不能与原版合并。
- controlled 比较仍固定相同 LLM backbone、采样与请求/usage 记账，保留各方法的 prompt/候选策略；Gandalf 的 DQN 不强加 LLM。embedding 属于预处理模型，单独记录版本和成本，不计为 chat LLM 请求。
- 相同框架/设备、已审计 scope、训练/测试与历史 bug 截止、初始数据、总预算、重试归属仍需服务器落地；本地选择不得按最终测试结果调参。Gandalf `model_test` 与 CRAFT/DLLens/MirrorFuzz `api_test` 分开比较。
- 共同比较使用统一重放及去重口径，不把 Gandalf 的奖励或各工具的原生阈值当共同 oracle。默认报告仍 `comparable=false, ranking_available=false`，未知指标保持空值。

本轮验证：约束求解和拒绝语义不明表达式、共同属性提取、变异边界与种子、奖励/策略/CFG、缓存数值/完整性/合成数据门禁、真实官方消费者读取与匹配接口。此阶段的 49 项检查记录于 `reports/reimplementation/verification.json`。
