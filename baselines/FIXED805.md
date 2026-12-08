# TF→PT 固定源输入补充实验

本轮使用 CRAFT 公开提交 `1c1c5349edcad9910c15ea9e2511880324ad278d` 的 TensorFlow 源队列：1053 个候选中的 805 个源端可执行样例，178 个 API。所有方法保留完整 805 分母。线上已有 CRAFT、CrossProbe、TensorScope、XAMT 双向结果，新增 DLLens/MirrorFuzz 只有 PT→TF；Gandalf 原 TF→PT 目录是独立 45×10 套件，不代表完成了 805 例迁移。

新代码 `fixed805.py` 及辅助模块是明确标记的本地方向适配，旧 `fixed700.py` 及已发表 PT→TF campaign 不变。DLLens 使用固定官方 counterpart prompt、每例一个首候选和最多一次反馈；MirrorFuzz 原样调用官方 Mather 的 OS/PS 排序，取 top-1 目标，再使用本地迁移 prompt 和一次执行异常反馈。完整原始 fuzzing、输入变异、DQN 和缺陷发现率不属于本任务。

输入从公开 ZIP 按每文件 SHA256 提取。源脚本使用 source.npz；新 tensor(key) 从同一数组创建对应 PyTorch tensor，dtype 来自源程序 tf.convert_to_tensor 的显式声明，保持形状和值。PyTorch 不支持的字符串 dtype 不静默编码为数值。源 TF 原程序独立重放并保存数值诊断；不向模型提供参考输出。目标需要原生 PyTorch 操作和正常执行；P 依六维规范另行双份独立 agent 审核，不能由 allclose 或 S 自动生成。

框架与模型沿用 TensorFlow 2.20.0、PyTorch 2.7.1、NumPy 1.26.4、macOS ARM64 CPU；Qwen 固定 qwen-plus-2025-12-01，temperature=0，非 thinking，max_tokens=4096，4 workers，HTTP 超时90秒/执行超时60秒。每次请求及响应留存，未知用量不填零，不上传对话或审核 agent 的 token 账本。

v2 显式修正旧 DLLens v1 已披露的未知数值比较问题：仅执行失败或 agrees=false 才触发反馈；agrees=null 不称为不一致，也不自动修复。观测到的网络异常按请求保存、用量未知且不重发；继续尚未请求的样例。两方向不能假定修复次数或总预算相同。历史 CRAFT 用量和 P 来源不完整，不据此宣称严格等预算排名。

MirrorFuzz metadata 来自与线上 CrossProbe 相同的 runtime collector：178 个 TF 源 API、1428 个公开 PyTorch 目标 API；不读取现有目标映射或历史目标输出。使用已校验 BGE-M3 revision 5617a9f61b028005a4858fdac845db406aefb181，三字段 dense cosine、leaf 名、512 token、FP32 CPU，缓存本地重建。最高相似度不保证语义等价，此假设随结果披露。

Gandalf 直接运行已发布 tensorflow2pytorch native adapter、固定353文件官方源码及已有绑定，不扩大映射或按成功率调整算子。其805例迁移结果将另存 `tensorflow2pytorch/migration_results`，保留原 `results` 套件。

## 官方组件与本地实现的边界

| 方法 | 保留的官方组件 | 本轮本地适配与假设 |
| --- | --- | --- |
| DLLens | 锁定提交的 counterpart 提示词、API 发现规则 | 固定源样例替代输入生成；统一 Qwen 调用、PyTorch 执行器和一次反馈；未运行完整约束提取、变异及 fuzzing。 |
| Gandalf | 锁定的 353 文件引擎和已发布 native interpreter 适配 | 复用现有 TensorFlow→PyTorch 绑定和布局转换，不新增算子映射；不运行原始 DQN 搜索。 |
| MirrorFuzz | 锁定的 Mather.py 操作/参数相似度排序 | 从当前框架文档重建 BGE 缓存；使用 leaf 名、512-token 截断和 top-1 目标；固定源迁移提示词与执行失败反馈为本地实现，并非原始缓存或完整 fuzzing。 |

官方源码提交与校验方式见 [sources.lock.json](sources.lock.json)。DLLens 官方发现范围外有 17 例：decode_base64 2、decode_csv 4、encode_base64 5、approx_max_k 4、quantize 2。完整适配仍执行这些样例，另给出保留 805 分母的官方范围投影，避免把扩展范围归给原版。

文档采集在执行环境进行，PyTorch 为 2.7.1。Embedding 和官方匹配器在独立预处理环境运行：PyTorch 2.9.1、NumPy 2.1.3、transformers 4.41.2，CPU FP32；该环境不执行目标样例。74 项回归测试在对应环境分工验证：执行环境通过 69 项，另外 5 项 Z3/scikit-learn 组件测试在预处理环境通过；新方向的 6 项测试均在执行环境通过。

## 命令

```sh
python -m experiments.code.crossprobe.tools.prepare docs --direction tensorflow2pytorch --output baselines/work/fixed805/runtime_docs.json
python -m baselines.fixed805 catalog --docs baselines/work/fixed805/runtime_docs.json --output baselines/work/fixed805/mirror
# 以下一条使用预处理环境；BGE_MODEL_DIR 为固定 revision 的本地权重目录
python -m baselines.mirror_cache build --backend transformers-cls --model-path BGE_MODEL_DIR --model-revision 5617a9f61b028005a4858fdac845db406aefb181 --catalog baselines/work/fixed805/mirror/catalog.json --device cpu --name-policy leaf --batch-size 4 --max-length 512 --output baselines/work/fixed805/mirror/cache
python -m baselines.fixed805 match --cache baselines/work/fixed805/mirror/cache --output baselines/work/fixed805/mirror/matches
python -m baselines.fixed805 run --method dllens --output baselines/runs/fixed805-20261208-v3/dllens --key-file PRIVATE_KEY_FILE
python -m baselines.fixed805 run --method mirrorfuzz --mapping baselines/work/fixed805/mirror/matches/mapping.json --output baselines/runs/fixed805-20261208-v3/mirrorfuzz --key-file PRIVATE_KEY_FILE
python experiments/code/gandalf/tools/run.py migration --direction tensorflow2pytorch --upstream-dir PINNED_ENGINE --output-dir baselines/runs/fixed805-20261208/gandalf
```

配置和生成器在首个真实请求前冻结；恢复必须验证原哈希，不因结果不理想重发已完成请求。原始数组、模型响应、代码、失败和阶段选择保持可复核。

Gandalf 原生数值诊断沿用发布代码：float64 的 atol=1e-8、rtol=1e-7，其他浮点为 1e-5，并检查 dtype；DLLens/MirrorFuzz 反馈诊断为统一 1e-5。诊断定义单列，均不用于生成 P 或跨工具数值优劣排名。

## 检查器更正与请求复用

v2 曾将源程序的无害类型诊断打印误拒，已停止该批生成并发布 v3 更正。原始记录、版本和未知用量保留；相同完整请求的响应按哈希复用，未回复请求不重发，未采用的旧反馈计入额外实际开销。详见 [更正记录](reports/fixed805/harness_v2/README.md)。正确的核心计算仍须原生执行并接受独立 P 审核。

本轮 v3 的本机命令另外传入 `--source-reference baselines/reports/fixed805/harness_v2/source_reference.json`；DLLens 还传入 `--reuse-requests baselines/reports/fixed805/harness_v2/request_pool.json`。这两个选项仅适用于保留原始证据的作者环境；新机器可省略，建立新的完整运行，不自动访问原绝对路径。
