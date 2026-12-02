# CRAFT 与 CrossProbe 的 TensorFlow 到 PyTorch 对比

**最新扩展（2026-11-17）**：已补 CRAFT `bitcast` 等15项映射/适配，并在同一12条输入上完成四组小批量。CRAFT补齐版 S12/P11、原V4 S12/P12、Flash自动匹配 S11/P10、BERT复现诊断 S8/P7。Turbo返回429，经用户允许改用可用Flash。见[最新报告](extensions/matcher_ablation_20261117/docs/RESULTS.md)；下文V4原批次保留。全量等待用户确认。

本目录保存本次实验的方案、原始输入快照、CrossProbe 缺失环节的论文重实现、CRAFT 完整流程适配、执行与意图审查工具。主指标为可执行迁移数量 S、成功率 S/N，以及独立审查后保留核心测试意图的可执行数量 P。

**V4 的 12 条配对小批量及意图审查已完成：CRAFT S=11、P=10；CrossProbe 近似变体 S=12、P=12。全量等待用户确认。** 210 个 API 已全部完成决策：167 个可映射、38 个不支持、5 个不确定；最终映射及语义审查已冻结。原 BERT V1–V3 的失败工件保留。结果和布局裁决说明见 [小批量报告](docs/PILOT_V4_REPORT.md)，变体边界见 [V4 继续方案](docs/V4_CONTINUATION_PLAN.md)。

完整方案见 [实验方案](docs/EXPERIMENT_PLAN.md)，CrossProbe 的上游错误、缺失环节及重实现假设见 [补齐说明](docs/CROSSPROBE_RECONSTRUCTION.md)，源数据与 CRAFT 适配见 [数据和方法说明](docs/CRAFT_AND_CORPUS.md)，意图审查见 [审查规范](docs/INTENT_AUDIT.md)。当前状态及进入条件见 `results/preparation/implementation_verification.json` 和 `docs/STATUS.md`。

## 顺序与运行命令

以下命令在项目根目录 `D:/graduate/DFrameworkTest` 运行。主方法环境为 TensorFlow 2.20.0、PyTorch 2.7.1+cpu 的现有 `tf_env`；文档匹配训练使用单独的现有辅助环境。两个主方法使用同一解释器。

```powershell
$experimentDir = 'D:\graduate\DFrameworkTest\experiments\craft_vs_crossprobe\tensorflow2pytorch'
$pythonRuntime = 'D:\anaconda3\envs\tf_env\python.exe'
$env:PYTHONPATH = Join-Path $experimentDir 'code'
& $pythonRuntime -B -X utf8 "$experimentDir\code\prepare_data.py" --prepare
& $pythonRuntime -B -X utf8 "$experimentDir\code\prepare_data.py" --materialize --preflight --fill-pilot --split pilot
& $pythonRuntime -B -X utf8 "$experimentDir\code\run_experiment.py" --phase verify
```

`verify` 检查补齐实现、离线测试、当前模式的匹配工件、独立实现审查、源端预检和输入哈希；不调用生成模型。V4 校验冻结的匹配清单、请求、映射和审查记录，历史 BERT 模式才检查训练权重。未通过时 `pilot/full` 会拒绝运行。

CrossProbe 的文档采集、同名配对审查、训练、构建命令及重实现假设由补齐说明给出。已经生成的检查点和配对表不应被复跑准备命令覆盖；重建时保留旧版本和输入校验值。

通过实现验收后，隐藏输入本轮 DashScope 密钥，开始小批量：

```powershell
& "$experimentDir\tools\run_with_key.ps1" --phase pilot --run-name pilot_v4_new_run
```

每次运行必须使用新目录。`results/<run-name>/reviews_template.csv` 是审查模板，填写成 `reviews.csv` 后复算；需要裁决时添加 `adjudications.json`。每个可运行结果需要两份独立审查与实际证据，尚未审查完成时 P 为待审。

```powershell
& $pythonRuntime -B -X utf8 "$experimentDir\code\run_experiment.py" --phase summarize --run-name pilot_v4_new_run
& $pythonRuntime -B -X utf8 "$experimentDir\code\run_experiment.py" --phase verify-pilot --run-name pilot_v4_new_run
```

只有完整小批量及审查通过、代码与协议版本保持一致后，才能预检全量并运行：

```powershell
& $pythonRuntime -B -X utf8 "$experimentDir\code\prepare_data.py" --materialize --preflight --split all
& "$experimentDir\tools\run_with_key.ps1" --phase full --run-name full_after_verified_pilot_v1
```

全量预检要逐条覆盖原始 1,053 个 ID，并同时保存未进入正常执行口径的原因。筛选失败、无目标映射、目标不支持和生成失败仍是共同分母中的方法未成功，不能分别缩小分母。

## 记录位置

| 路径 | 内容 |
| --- | --- |
| `sources/` | 原论文、上游材料及来源校验 |
| `data/snapshots/`、`data/all_cases.jsonl` | 原始 CRAFT 实现与 1,053 条任务清单 |
| `data/cases/` | 冻结输入、源程序及源端预检 |
| `data/crossprobe_public_docs_v2.json`、`data/anchor_reviewed_v2.json` | 独立公共文档与配对审查 |
| `data/alignment_encoder_v3/` | 实际微调的 BERT 编码器、向量、训练检查点和验证记录 |
| `inputs/crossprobe_alignment_v3/` | 历史 BERT 候选知识库与未通过的语义审查 |
| `inputs/crossprobe_alignment_v4/` | 当前冻结的 Qwen 与文档审查映射、逐 API 决策及通过的语义审查 |
| `code/`、`tests/` | 两方法适配、执行/审查工具及离线验证 |
| `configs/protocol.json` | 模型、预算、随机种子、分母和阶段配置，无密钥 |
| `results/` | 准备验收、各次独立实验、逐条证据和汇总 |

不修改 CrossProbe 原版仓库，不覆盖 CRAFT 既有实验，不混用旧日志。API 密钥仅存在于调用进程的环境中，生成程序不继承密钥。
