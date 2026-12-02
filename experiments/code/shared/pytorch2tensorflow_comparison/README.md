# CRAFT 与四个对照实现的 PyTorch → TensorFlow 对比

本目录保存共同协议、FreeFuzz 原始数据快照、源端预检、运行入口和按原始用例汇总的三项指标。方向专用实现位于各对照目录的 `pytorch2tensorflow/code/`。每个运行名下分别保存冻结源工件、各方法的映射、请求、执行证据和意图审查记录。

## 数据与共同范围

原 `pt_tf_test/llm_enhanced_compare.py` 从本机 MongoDB 的 `freefuzz-torch.argVS` 按 API 查询。已实查 MongoDB 8.0.12 的该集合有 **465 个 API 文档**，与本地 FreeFuzz 的 `dump/freefuzz-torch/argVS.bson` 逐文档一致。快照采用 MongoDB Canonical Extended JSON，保留原始记录 ID、参数和值类型。 [快照指纹与统计](data/snapshots/input_lock.json)

每个 API 的候选数取参数列表的最大长度，最少一条。同一个索引逐字段取值，较短的非空列表沿用最后一个候选，空列表表示未提供该参数。这沿用旧 CRAFT 的取样规则，共 **12,329 个可索引候选**。旧命令行默认每个 API 最多三个，形成 **988 个预检前候选**。`--cases-per-api 0` 可选择全部候选。正式 N 由选定方案的 PyTorch 源端预检决定。

PyTorch 描述符只包含 shape/dtype 时，按用例派生种子一次性生成实际数值。保留标量、嵌套张量列表、位置参数、关键字参数和变长参数的结构。可支持的 `nn.Module` 冻结初始化状态，结合构造参数补全缺失的 forward 输入，并标记 `forward_input_inferred`。无法解释的 dtype、缺少必需数据、超出资源上限和源程序执行失败均保留原因。所有实现只接收相同的通过预检的 `case_id` 和输入存档。

Windows CPU 环境使用 Python 3.10.18、PyTorch 2.7.1、TensorFlow 2.20.0、NumPy 1.26.4。基础种子为 `20261116`，单次框架执行超时 60 秒。主比较使用相同的冻结输入。TensorScope 转换单独计时，数值一致性检查采用 `atol=rtol=1e-5`。 [统一协议](configs/protocol.json)

## 方法与指标

| 方法 | 本方向的适配 |
|---|---|
| CRAFT | 冻结旧 PyTorch→TensorFlow 映射表。补齐具名绑定、共享输入、整型归约 dtype、卷积权重和数据布局、输出诊断，以及固定输入修复与后代分流。 |
| CrossProbe Flash 自动匹配 | 从冻结公共文档检索 TensorFlow 候选，`qwen-flash` 做匹配决策，Qwen Plus 每例单次迁移。 |
| CrossProbe 手动复现 BERT 匹配器 | 使用已有微调 BERT V3 编码和已审同名锚点，在 TensorFlow 目标池重新排序。沿用原标定阈值，Qwen Plus 每例单次迁移。 |
| TensorScope | `torch.onnx.export` 到 ONNX opset 17，`onnx2tf` 转为 TensorFlow 图，Z3 检查实际签名的固定输入约束，再在独立 TensorFlow 进程执行冻结 GraphDef。 |
| XAMT 2025 | 沿用本地 Sentence-BERT 和三阶段匹配。按论文的 PyTorch 规范顺序绑定到 TensorFlow 参数，保留固定原输入。 |

S 为在冻结输入上实际完成 TensorFlow 原生执行的原始用例数，成功率为 `S/N`。P 为 S 中经双审或独立仲裁判定 `preserved` 的用例数。六项标准沿用核心计算、数据与结构、参数、边界、已编码测试性质和核心运算执行。数值一致性单独记录，后代工件有独立 ID。缺映射、筛选失败、转换失败和目标运行失败都保留在共同 N 中。

## 验证和正式入口

2026-11-23 的 `verify_v4_20261123` 已通过。7 条真实 argVS 用例全部通过源端预检，五个实现共生成 35 条终态。CRAFT 得到 7 条可运行目标，Flash 6 条，BERT 4 条，TensorScope 7 条，XAMT 3 条。验证中的筛选和无匹配终态保留在共同分母。Qwen 使用离线回复，PyTorch 和 TensorFlow 实际执行，BERT 和 SBERT 使用本地工件。P 通过双审与分歧处理逻辑校验，验证记录中保持待审。正式全量由下方入口启动。 [最终小样本验收](results/verify_v4_20261123/readiness.json)

从仓库根目录执行下面的 Windows PowerShell 命令。小样本验证直接使用已冻结的真实 argVS 记录和本地 PyTorch、TensorFlow、BERT、SBERT、ONNX/Z3 环境。Qwen 请求使用离线测试回复。验证结果保存在 `results/<验证名>/readiness.json`，各方法的执行证据保存在同名子目录下。

```powershell
$experimentPython = 'D:/anaconda3/envs/tf_env/python.exe'
& $experimentPython -B -X utf8 -m experiments.pytorch2tensorflow_comparison.tests.verify --run-name verify_local_v1
```

正式运行先准备源端，再运行指定方法。`run` 在所选方法需要时，使用 `CRAFT_PT2TF_API_KEY` 调用阿里 DashScope。各方法可分别启动，命令使用同一运行名和共同源端。进程中断后可用相同命令续跑。完成的源端和方法记录逐例复用，已完成模型响应按请求指纹复用。代码、源快照、映射或解释器发生版本变更时使用新的运行名。

```powershell
& $experimentPython -B -X utf8 -m experiments.pytorch2tensorflow_comparison.code.run_experiment prepare --run-name pt2tf_v1
& $experimentPython -B -X utf8 -m experiments.pytorch2tensorflow_comparison.code.run_experiment run --run-name pt2tf_v1 --methods tensorscope xamt
& $experimentPython -B -X utf8 -m experiments.pytorch2tensorflow_comparison.code.run_experiment run --run-name pt2tf_v1 --methods craft crossprobe_flash crossprobe_bert
& $experimentPython -B -X utf8 -m experiments.pytorch2tensorflow_comparison.code.run_experiment summarize --run-name pt2tf_v1
```

`--max-batches` 可限制每个选定方法本次新增执行的批数，每批 50 条。审查时以方法结果目录下的 `reviews_template.csv` 为模板，填写 `reviews.csv`，有分歧时在同目录记录 `adjudications.json`，再执行 `summarize`。每条目标至少两份独立意见，仲裁需要第三位独立审查者。迁移未完整时 `S_over_N` 为 `null`，仍有待审或待裁决时 P 为 `null`，已完成的意图保留数见 `P_reviewed`。

## CRAFT 与 CrossProbe Flash 正式运行

`pt2tf_20261124` 根据冻结库存的顺序，为两个方法分配相同的 50 条源端合格用例。源预检和迁移逐条保存终态，每批报告包含用例 ID、结果与指纹。源端预检全部结束时确定全量 N。 [MongoDB 核验](results/pt2tf_20261124/mongo_preflight.json) · [运行进度](results/pt2tf_20261124/progress.json) · [首批报告](results/pt2tf_20261124/batches/batch_0001.json)

批次协调程序复用已有终态和模型回复。每个模型请求进程读取本批登记的用例及 API，保留发生过的请求错误和收到的回复。历史初始目标可在 CRAFT 方法目录的 `local_native_candidates` 中核对，正式口径以 `tasks` 下的终态和共同汇总为准。 [批次协调程序](tools/run_batches.py) · [DashScope 请求记录](results/pt2tf_20261124/dashscope_authorization.json)
