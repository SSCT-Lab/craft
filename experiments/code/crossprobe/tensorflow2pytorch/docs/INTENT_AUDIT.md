# TensorFlow 到 PyTorch 的统一执行与核心测试意图审计

两种方法共用 `code/execution.py` 的子进程执行器。执行成功与保留核心测试意图分别记录；输出相等不作为迁移成功或意图保持的硬条件，因为真正的框架缺陷也可能造成输出不一致。

## 指标与计数单位

每个冻结的原始种子向 PyTorch 的一次迁移是一个样本。修复重试不增加样本数，fuzzing 新样本也不混入原始种子的分子。完整分母 N 对两方法相同；筛选拒绝、未生成代码、语法错误、执行失败和超时仍需保存对应失败记录。

S 为在目标框架正常执行结束的用例数。统一执行器要求语法有效、没有使用 TensorFlow 完成目标计算、退出码为 0、没有超时，并实际观察到 PyTorch 操作。只打印、`pass` 或未调用的函数定义不能算执行成功。错误地把核心算子改成 `torch.zeros` 等仍可能具有可执行性，需由下面的意图审计识别，不能把“运行成功”预先等同于“正确迁移”。

P 为 S 中审计结论是 `preserved` 的数量，因此 P 不超过 S。`changed` 和 `uncertain` 都不计入 P。尚未审核的可运行样本属于 pending，必须明确报告；不能将尚未审核的 P 当成最终对比结果。

## 固定执行条件

执行环境为 CPU；NumPy、Python、PyTorch 的随机种子固定。BLAS 和框架线程数设为 1，禁用可见 GPU，不从父进程继承 API 密钥、token 或口令环境变量。运行目录为该用例的独立产物目录，标准输入关闭。标准输出和错误分别限长保存，完整字节数和截断状态单独记录，避免日志输出过多导致阻塞。

Windows 超时调用 `taskkill /PID <pid> /T /F` 清理进程树；Unix 使用单独进程组并执行 SIGKILL。运行产物目录禁止覆盖。所有运行保存目标源码 SHA256、解释器路径、种子、超时、退出码、日志、静态检查和运行轨迹。

进程只获得运行所需环境，不获得模型客户端或凭证文件路径。此执行器不是操作系统安全沙箱，原始研究代码仍能访问当前用户有权限读取的文件；执行前必须审查生成程序，不应将其作为运行不可信外部代码的安全隔离措施。不要在目标程序目录复制密钥文件。

## 自动证据与人工结论

静态检查识别导入别名下的 TensorFlow 调用，拒绝动态 eval/exec/import 绕过以及嵌入的密钥字面量。TensorFlow 的未使用 import 单独记录，不凭 import 本身认定已经发生源端计算。

运行阶段使用 PyTorch dispatch 记录实际 ATen 操作，并对各方法自己提供的目标核心 API 记录参数、返回值、形状、dtype、设备、有限值预览和原始字节哈希。CRAFT 的目标映射不能作为 CrossProbe 自动判错的标准；等价 API 组合可以成立，具体语义由源测试意图和目标实现证据确认。数据过大、特殊布局或特殊 dtype 无法完整捕获时会显式标记，不能自动补成“意图保持”。

以上证据只辅助审计，不自动产生 `preserved`。核心审计维度如下。

| 审计项 | 通过条件 | 常见改变意图的行为 |
|---|---|---|
| core_operation | 执行同一数学运算或语义等价的 API 组合 | 删除核心操作、替换成常量结果、只执行辅助算子 |
| tensor_data_and_structure | 保留冻结数据、shape、dtype 及其语义；布局转换有对应解释 | 随机重采样、把整数改浮点以绕过支持限制、丢弃 batch/channel 维度 |
| parameters | axis、keepdims、padding、stride、reduction 等保持等价 | 省略非默认参数、改变轴、改变求和与均值 |
| boundary_condition | 原用例针对的空张量、边界值、NaN/Inf、极端维度等仍被测试 | 删除空输入分支、截断极值、屏蔽 NaN |
| property_assertions | 保留原测试实际承载的检查目标、输出结构或不变量 | 删除关键断言、仅检查“没有异常”、计算后丢弃关键分支 |
| no_bypass | 核心逻辑确实执行，未通过吞异常、提前返回等绕过 | `try/except: pass`、假分支、直接 `exit(0)` |

现有 CRAFT 结构化种子未保存的原始断言不能凭空补成源测试要求；应将该项标记 `not_applicable`，说明此处比较的是结构化种子所表达的计算意图。描述声称覆盖特殊值但冻结数据未包含这些值时，应记录为源语料质量问题，不归因于任何迁移方法。

## 复核流程

两方法生成之前先调用 `build_source_intent_contract` 冻结源测试卡：原始描述、源 API、输入与参数、实际数组形状/dtype/哈希/非有限值计数，以及 source.py、source.npz、frozen_case.json、frozen_inputs.npz 四份文件哈希。该卡不含 CRAFT 的目标映射，也不读取任何目标生成结果。

1. 用 `build_audit_record` 为所有可运行结果生成证据记录；每项起始均为 uncertain。
2. 用 `export_audit_csv` 导出复核表。默认不显示方法名列，但文件路径仍可能透露方法；严格盲审时应先复制成随机编号证据包。
3. 两名独立审查者分别填写六项 checklist、最终标签、理由、实际证据文件和审查者身份。允许独立审查代理，但不接受测试生成器对自己生成代码的无证据自评。
4. 各维度可填 `pass`、`fail`、`not_applicable` 或 `uncertain`。判 preserved 要求全部 pass/不适用，且核心操作、无绕过两项必须 pass。判 changed 必须至少一项明确 fail。
5. 两人一致才形成 agreed 结论；分歧需由不同于前两人的第三方裁决，或保持 uncertain。尚缺复核人数的样本为 pending。
6. 汇总时保存原始复核表和裁决记录，报告 N、S、S/N、P，以及 changed、uncertain 和 pending 数量。全量扩展前应完成小批量复核，排除统计或适配器错误；不要求任一方法取得预设胜率。

审计者可以看到源码、原始描述、冻结输入和目标轨迹，但不能仅凭目标与源输出在容差内相等认定意图保持。数值巧合、零输入或广播可能让错误计算也产生相同输出。

## 接口

```python
execution = execute_target(code, output_dir, python_executable=python_path,
                           expected_api=method_own_target_api, seed=case["seed"])
audit = build_audit_record(case, method, execution)
export_audit_csv([audit], audit_csv)
final = finalize_audits([audit], read_review_csv(audit_csv), minimum_reviewers=2)
metrics = summarize_metrics(results, final, expected_case_ids=frozen_case_ids)
```

`source_preflight` 是公共输入准备阶段的源端证据，不是 CrossProbe 的目标映射提示材料。与执行器相关的配置只含路径和种子，不含 API 密钥。
