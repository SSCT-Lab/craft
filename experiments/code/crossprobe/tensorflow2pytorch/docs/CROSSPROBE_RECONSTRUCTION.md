# CrossProbe 必要环节补充与复现边界

本实验使用 CRAFT 已有 TensorFlow 算子种子比较测试迁移能力，因此将 CrossProbe 的历史 issue 输入替换为共同的算子测试输入。API 对齐、筛选和用法对比提示仍按 CrossProbe 的方法组织。结果应标为“CrossProbe 论文引导重实现，CRAFT 共同种子，Qwen Plus”，不能宣称逐项复现作者原论文的 GPT-4o 和历史 issue 实验。

本文件记录原版核查与 V1–V3 的 BERT 重建尝试及失败门槛。用户随后授权的 **Qwen 对齐加独立人工审查 V4** 是另一个明确标注的实用变体，见 `docs/ALIGNMENT_V4.md`；不能把旧 BERT 版本的失败状态自动套用到 V4，也不能把 V4 结果称为作者原始模型的精确复现。

## 论文依据和公开实现核对

- [CrossProbe 作者发布的正式论文](https://hguandl.github.io/publications/crossprobe/issta25main-p1868-p-cc490847f5-128754-final.pdf)，§3.1–3.4，PDF 第 8–11 页；本地保存于 `sources/crossprobe.pdf`。
- [CrossProbe 原版仓库](https://github.com/CrossProbe2024/CrossProbe)，本机原版目录为 `D:\graduate\CrossProbe_original`。该目录只读。
- 论文参考文献 [6] 指定的[官方 Zenodo 归档](https://zenodo.org/records/15201811)，2025-04-12 版，DOI `10.5281/zenodo.15201811`。已下载 `sources/CrossProbe-2025-04-12-zenodo.zip`，验证其公开 MD5；共 6,534 个文件，未找到作者匹配模型权重。README、两个 notebook 以及 500 行 CSV 与本机原版在换行符规范化后完全相同，CSV 解析结果逐行相同，未包含另一份论文验证配对或训练实现。归档核查证据为 `data/crossprobe_zenodo_audit.json`。
- `docs.ipynb`、`generation.ipynb` 和 `test.ipynb` 是所核对的入口；本实验不用其自动执行单元或输出充当新结果。

| 论文或运行必需环节 | 原版现状 | 补充与验证 |
|---|---|---|
| 明确源目标方向 | 入口把 `PyTorch` 与小写 `torch` 混用，容易选错方向 | 新适配器固定 TensorFlow → PyTorch，不靠大小写子串推断 |
| 正确识别源代码使用的 API | 原提取器使用 `TensorFlow.` 前缀，实际代码通常为 `tf.`；未正确覆盖别名导入 | AST 解析标准导入、别名导入、`from` 导入、可调用别名与字面量 `getattr`；动态不可解析的核心调用不被偷偷接受 |
| API 查询接口 | 上下文函数期待 `framework/similar_api`，实际 CSV 提供 `tf_api/tf_doc/pytorch_api/pytorch_doc/similarity` | 以实际 CSV 列建立源 API 索引，显式规范化 `tensorflow.`/`tf.`，缺配对返回筛选失败 |
| 同名 API 配对 | notebook 仅对原始描述向量计算相似度，未接入论文同名配对流程 | 独立采集两框架公共 API 文档；以同名候选生成审查表，仅人工核对通过的配对进入训练与同名映射 |
| 用同名配对训练 BERT 描述匹配器 | 未找到训练脚本、训练参数及作者权重；直接使用 `bert-base-uncased` 原始向量 | 提供可运行的 BERT 编码、带正则的残差投影训练、按名称隔离的校准与检索检查、阈值选择和检查点；训练清单明确重实现假设 |
| Screening | 原生成入口未完整接入“必要 API 无对应功能则不转换” | 所有必要框架 API 均须有映射，任一缺失都记 `screened_out`，不调用生成模型；共同分母不因筛选而缩小 |
| Distinction 的参数与例子知识 | 存在上下文函数，但接口错误阻断；原 CSV 描述也不含完整用法 | 用运行时公开 API 的真实签名、文档参数段和示例段，逐 API 组成源/目标用法对比；文档没有的部分明确标为缺失，不能编造 |
| 生成模型替换 | 原公开入口以 GPT/Ollama 为示例 | 注入统一客户端，限定 `qwen-plus` 系列；一次生成、不加 CRAFT 式执行反馈修复或 fuzzing |
| 执行及核心测试意图 | 原 `test.ipynb` 的语法/进程检查不足以证明功能保持 | 使用两方法共同的执行与意图审查组件；`generated` 状态不等于可运行，更不等于意图保留 |

## 为什么不能直接把原 CSV 当成论文完整对齐结果

原 CSV 有 500 条记录，TensorFlow 侧均使用 `tensorflow.python.*` 内部实现路径，并非本实验种子实际调用的 `tf.*` 公共路径。但内部路径不等于没有公开导出，不能只因安全前缀替换后交集为零，就判断表中没有可对应公共 API 的条目。

进一步以文档内容规范化匹配公共导出别名：首 250 字符完全相同的两端匹配有 12 行，其中涉及 6 个共同源算子；首 500 字符有 10 行、涉及 5 个源算子；完整至 2,000 字符有 7 行、涉及 3 个源算子。该步骤只定位潜在同一 API 的导出身份，不证明源目标语义相同。六个源算子对应关系却为 softmax 交叉熵→vmap、转置卷积→interpolate、concat→unravel_index、transpose→chain_matmul、log_softmax→dropout2d、exp→cdist，均不能作为直接等价算子配对。另有 `zeros_like_v2 → pad_packed_sequence` 等不相关条目。因此仅改字段、前缀或恢复公开导出别名，不能修复对应关系本身的语义错误。完整潜在别名与描述证据保存在 `data/crossprobe_published_alias_audit.json`。

因此原 CSV 保留作公开工件对照，不把其筛选结果当作“论文完整 CrossProbe”的主实验。主实验使用独立重建的对齐知识库。它只能读取共同源 API 名称和两框架公开文档，不读取 CRAFT 的目标映射、迁移日志或成功标签。

## 对齐重实现的固定选择

论文说明了“同名配对 → 使用描述训练 BERT → 以描述余弦相似度发现异名 API”，未说明训练负例、损失函数、冻结范围、阈值、超参数和检查点。以下投影方案是准备期重实现，已由独立语义审查拒绝；后续完整编码器方案的配置另列，二者均不是作者原参数。

1. 通过实际方法运行环境采集 TensorFlow 和 PyTorch 公共 API 名称、真实签名、完整 docstring 和文档哈希。TensorFlow 的 `math/nn/linalg/random/signal/image/sparse/bitwise/keras` 等命名空间和 PyTorch 的顶层、`nn/nn.functional/linalg/fft/special/optim/Tensor` 提供训练和候选语料。第二版语料排除非框架模块导入的可调用对象、非 `nn.Module` 的类型类，以及只有解析类型签名而没有功能文档的内部辅助项；候选全集与版本被固定。
2. 同名候选使用大小写一致的最后名称分量匹配，保留全限定名供审查。命名空间不同只意味着候选，不自动意味着语义相同。人工审查将不等价候选标为拒绝；未审查项不用于训练。
3. 使用本地 `bert-base-uncased`，注意力掩码均值池化，最多 128 token。描述预处理选取首段功能摘要、移除 callable 签名和 RST 标记，限 600 字符，避免两框架不同的 LaTeX/文档模板主导平均池化。冻结编码器，训练共享 768→768 零初始化线性残差，最终向量为 `normalize(BERT + 0.1 × projection(BERT))`。仅使用功能描述，不把参数/例子混进相似度训练；参数/例子用于后续 Distinction。
4. 同名名称组按固定种子 42 划分为训练 80% 和校准 20%；同一名称的别名配对不会跨组。每个正例从不同名称组采样最多 3 个合成负例。不同名称不必然不同功能，这是负例近似的限制。
5. 使用 AdamW，学习率 0.001，weight decay 0.0001，300 epoch。固定损失为 margin 0.05 的配对排序损失，加 0.2 倍正例余弦对齐损失、2 倍对冻结余弦的均方蒸馏约束，以及 0.001 倍残差权重平方和。残差与正则限制小语料训练破坏原始语义空间；BERT 和该投影都不使用 CRAFT 目标标签。
6. 在名称隔离的校准配对上选择 balanced accuracy 最高的余弦阈值，同分选更高阈值。同名人工通过配对优先保留；异名 API 采用训练后描述匹配中最高且通过阈值的候选，低于阈值保持未映射。
7. 保存训练/校准名称、损失、校准预测、完整目标空间中的留出名称 top-1/top-5 检索、权重、编码器信息、语料、嵌入缓存及审查表 SHA-256。校准分数只衡量对合成配对的区分度，不能直接证明异名 API 等价或当成迁移实验结果。匹配表还需要独立文档语义审查；未通过不能开始模型迁移比较。

第一版 48 个数学名称的低维投影在准备期暴露了严重误匹配，如矩阵求逆被匹配为叉积。相关工件保存在 `archive/alignment_projection_v1`，从未用于真实迁移比较。第二版在比较开始前扩展同名配对审查、规范功能摘要与候选全集，并固定上述残差正则配置。此处记录的是复现准备过程，不是根据两方法迁移输赢调参。

第二版确实训练了投影权重，但仍未恢复可信的异名匹配：192 条经独立审查的同名配对中，158 条用于训练，34 条用于校准；留出名称的完整目标空间检索 top-1 为 17.65%，top-5 为 29.41%。全体 210 个源 API 中有 200 个被算法接受，但其中 111 个是描述模型推断；独立审查发现 97 个类别错误、10 个未验证的限制性/组合对应、4 个需要用法对齐的合理对应。`tf.math.equal → GELU`、`tf.cast → matrix_exp` 等错误使准入门槛失败。这些数字是对齐准备质量检查，不是迁移成功率或方法对比结果。审查工件为 `inputs/crossprobe_alignment/quality_review.json`，副本保存在 `archive/alignment_residual_v2`。

## 第三版完整 BERT 编码器训练

第三版改为真正更新完整 Siamese BERT 编码器，更接近论文“训练 BERT”的描述，不以投影权重代替作者未公开的训练模型。它只运行一次预先固定的配置，再进行独立语义准入检查，不能因为 CRAFT/CrossProbe 的迁移输赢而继续调整。

- 仍使用 192 条独立审查的同名配对、第二版冻结公共文档和功能摘要预处理；不读取 CRAFT 目标映射或任何迁移结果。
- 同名或源/目标文档哈希相同的配对被合并为组，按种子 42 划分训练 80% 和留出校准 20%。完全相同的源/目标描述配对去重，避免公开导出别名被重复加权。
- 本地 `bert-base-uncased` 的全部编码器参数参加优化，掩码均值池化，序列上限 96，批量 4 个三元组，3 epoch。AdamW 学习率 `2e-5`，weight decay `0.01`，10% 线性 warmup，梯度范数截断 1.0。
- 每个训练正例只从不同已审查训练名称组的目标中选择负例，按冻结 BERT 余弦预选最接近的 10 个负例，逐 epoch 确定性轮换。损失为 margin 0.2 的余弦三元组排序损失，加 0.1 倍正例余弦对齐损失。不同名称的合成负例仍可能包含功能别名，这个近似限制保留在训练清单中。
- 阈值根据留出正例以及完整目标空间中最高的三个非同名/非同文档候选余弦校准，避免只用容易区分的随机负例。报告留出名称的完整检索 top-1/top-5 和独立映射语义审查，不用训练损失证明映射正确。
- 保存真正的完整 `encoder/model.safetensors`、配置、tokenizer、训练与校准拆分、固定负例、每步损失、全编码器参数更新证据、训练后语料嵌入和每个工件的 SHA-256。清单 `encoder_finetuned=true` 与 `checkpoint_files` 逐项绑定真实文件；不伪造投影文件满足检查器。
- 第三版单独写入 `data/alignment_encoder_v3` 和 `inputs/crossprobe_alignment_v3`。第二版失败工件保留。第三版的代码、训练或单元测试通过都不自动打开比较准入门槛；必须由独立文档语义检查确认该版本是否可用于实际实验。

第三版命令如下，训练过程不调用 Qwen 或任何生成式 API：

```powershell
& 'D:\graduate\CrossProbe_original\.repro\venv\Scripts\python.exe' -B code\alignment_encoder.py train `
  --docs data\crossprobe_public_docs_v2.json --anchors data\anchor_reviewed_v2.json `
  --output data\alignment_encoder_v3 --initial-embeddings data\alignment_model\embeddings.npz

& 'D:\graduate\CrossProbe_original\.repro\venv\Scripts\python.exe' -B code\alignment_encoder.py build `
  --docs data\crossprobe_public_docs_v2.json --anchors data\anchor_reviewed_v2.json `
  --model-dir data\alignment_encoder_v3 --tf-apis 'D:\graduate\DFrameworkTest\tf_pt_test\data\tf_test_cases.json' `
  --output inputs\crossprobe_alignment_v3\mapping.csv
```

第三版已经实际完成 87 个优化步骤，113 个去重训练配对、27 个留出配对，真实完整编码器权重为 437,951,328 字节；首层注意力查询权重的更新范数为 0.10455。留出名称检索 top-1 为 33.33%、top-5 为 44.44%；针对困难负例的校准 balanced accuracy 为 56.17%，阈值为 0.92566985。210 个源 API 中接受 108 个，包括 89 个人工核对的同名对应与 19 个模型推断对应，另外 102 个保持未映射。这些都是模型准备阶段统计，不是两方法迁移成功数量或成功率。

第三版仍出现 `tf.cast → Tensor.cumprod_`、`tf.bitcast → round`、`tf.gather → LazyConvTranspose3d` 等明显不相关配对。流程实现和模型训练已经补上，但作者的匹配模型能力没有恢复；因此不能声称 CrossProbe 完整复现或当前 baseline 已可用于可信的对比。实际迁移比较的准入门槛保持关闭，尚未调用 Qwen 生成比较测试。下一阶段需要作者的训练权重、训练材料或另行预注册的可信重建方案；不得从 CRAFT 目标映射填补模型答案、删除错误样本缩小分母，或把失败的准备结果解释成 CrossProbe 的方法劣势。

第三版独立审查工件为 `inputs/crossprobe_alignment_v3/quality_review.json`，与 CSV、文档、审查表、训练清单和六个真实编码器文件的哈希绑定。19 个模型推断对应全部审查后，16 个不等价、1 个组合关系未验证、2 个合理但需参数对齐；12 个预定小批量算子中有 6 个同名合理、2 个错误地被接受、4 个未映射。该版本明确未通过准入检查。逐项证据分别在 `inferred_semantic_review.json` 与 `pilot_pair_review.json`。

主实验必须先确认训练工件、文档和审查表哈希一致；`build` 会拒绝缺训练清单或检查点不匹配的情况。不能静默退化为未训练 BERT 或使用 CRAFT 映射替代。

## 与共同执行支架的接口

```python
adapter = CrossProbeAdapter.from_csv(mapping_csv, documentation=public_docs_json)
screening = adapter.screen(source_code, core_api=source_api)
result = adapter.generate(
    source_code, client=recording_client, model="qwen-plus", temperature=0,
    max_tokens=4096, intent=frozen_intent, core_api=source_api,
)
```

输入 `source_code` 是共同种子物化为真实 TensorFlow 调用后的脚本。核心 API 必须真实出现在源代码中。映射失败返回零次 LLM 调用；生成成功只返回代码与提示记录，执行和审查由公共支架负责。

`tf.constant`、`tf.convert_to_tensor`、CPU device/线程设置等有明确列出的支架规则。只有传入核心 API 且该操作不是被测核心 API 时，才可用这些固定输入构建规则而不要求算子映射；被测算子本身永远不能由豁免绕过。支架规则随筛选日志完整记录。它们只物化共同输入，不能作为目标算子的语义替代或额外修复。

## 运行命令与开始实验前的门槛

文档采集在方法环境执行，BERT 训练可在有 transformers 的辅助环境执行。辅助环境不执行迁移结果。

```powershell
# 1. 独立采集实际方法运行环境的公开文档
& 'D:\anaconda3\envs\tf_env\python.exe' -B code\alignment.py collect `
  --tf-apis 'D:\graduate\DFrameworkTest\tf_pt_test\data\tf_test_cases.json' `
  --output data\crossprobe_public_docs_v2.json

# 2. 生成同名候选，并逐项审查到 anchor_reviewed.json
& 'D:\graduate\CrossProbe_original\.repro\venv\Scripts\python.exe' -B code\alignment.py anchors `
  --docs data\crossprobe_public_docs_v2.json --output data\anchor_candidates.json

# 3. 在辅助环境训练；只使用本机已缓存的 BERT，不联网拉取替代模型
& 'D:\graduate\CrossProbe_original\.repro\venv\Scripts\python.exe' -B code\alignment.py train `
  --docs data\crossprobe_public_docs_v2.json --anchors data\anchor_reviewed_v2.json `
  --output data\alignment_model --encoder bert-base-uncased --epochs 300

# 4. 用训练后的模型重建配对表，固定后不按迁移结果调阈值
& 'D:\graduate\CrossProbe_original\.repro\venv\Scripts\python.exe' -B code\alignment.py build `
  --docs data\crossprobe_public_docs_v2.json --anchors data\anchor_reviewed_v2.json `
  --model-dir data\alignment_model --tf-apis 'D:\graduate\DFrameworkTest\tf_pt_test\data\tf_test_cases.json' `
  --output inputs\crossprobe_alignment\mapping.csv

# 5. AST、筛选、文档接入、方向、单次生成、模型限制和训练工件门槛测试
$env:PYTHONPATH = 'code'
& 'D:\graduate\CrossProbe_original\.repro\venv\Scripts\python.exe' -B -m unittest discover -s tests -v
```

必须先通过代码测试、同名配对审查、训练/校准和映射工件校验，再运行真实模型的小批量比较。小批量与全量共用已冻结配对表；不得看过小批量输赢后为 CrossProbe 增加修复轮次、补入 CRAFT 映射，或改变筛选分母。确需修复支架错误时，新建运行批次并使旧批次作废，两方法共同重跑。
