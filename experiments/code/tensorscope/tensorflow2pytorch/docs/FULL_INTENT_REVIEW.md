# TensorScope全量核心测试意图审核

日期：2026-11-18。新增365条审核及最终完整性校验均已完成。用户在阅读外发范围后明确回复“确认允许”，授权已记录；初版6项离线检查通过，网络调度修订后9项检查通过。

## 完成结果

2026-11-18 13:34（北京时间）完成：新增333条preserved、32条changed、0条uncertain；复用小批量10条preserved，总P=343，待审=0。N=805，S=375，成功率46.58%。730份A/B初审、23份C核验；共793次HTTP尝试，已知tokens=27,670,529，36次无usage的尝试单列。

[最终报告](../results/full_tensorscope_v1_20261117/FULL_REPORT.md)、[最终校验](../results/full_tensorscope_v1_20261117/intent_review/final_verification.json)、[1053条联合索引](../results/full_tensorscope_v1_20261117/case_index.reviewed.csv)。意图标签是Qwen辅助判断，非人工真值，32条changed的完整理由已单独导出供复核。

## 固定审核范围

迁移执行阶段已完成1053条原始任务，其中源端有效N=805，成功迁移S=375。直接复用小批量12条终态及其中10条已确认意图保持的审核；只对新增365条成功目标审核。不重跑源/目标程序，不运行CRAFT，不修改原迁移检查点或已有标签。

六项标准沿用小批量：核心计算、输入数据及结构、参数、边界、原测试明确表达的检查性质、无绕过。输出数值一致不自动通过；原种子缺失的断言不能凭空补入。有效changed或uncertain标签不重复请求以追求通过。

## 模型及审核证据外发范围

沿用阿里云百炼`qwen-plus-2025-12-01`，temperature=0、enable_thinking=false、最大输出4096 tokens。A/B使用同一不可变审核包，但没有共享历史或标签；出现标签分歧时C仅依据原始证据独立核验。不是人工双审，同模型偏差可能相关。

如果获准外发，每次HTTPS请求会发送对应用例的源测试代码、已执行目标代码、合成输入的小数组完整值/大数组明确预览、ATen轨迹、转换图文字、约束、参数、源意图卡和证据文件路径。路径可能透露用户名和目录名。二进制ONNX仅提供指纹和文字图，不上传原二进制；不提供CRAFT对照结果或整个仓库/PDF。凭证仅用于HTTPS认证，不写入请求体、文件或日志。

365个用例覆盖86个TF API。审核包正文共26,943,495字节，最大655,691字节，保留完整文字证据，不静默截断。计划A/B共730次初始请求，分歧时另增C。初版传输/格式错误最多三次独立记账尝试；遇到长上下文超时和HTTP429后，按下面的调用调度修订继续，包含此前失败尝试在内每路最多六次。有效changed/uncertain结论均不重试。API使用量计入用户此前提供凭证所属账户，返回usage和无法确认的请求分别记录。

## 调用调度修订（不改变语义审核）

初版8路并发在已完成108条后因HTTP429限流暂停，另有大证据包超过90秒响应时限。修订只调整调用节奏：网络等待300秒，4个用例并发；以输入UTF-8字节数作为保守token上界加最大输出预算，在61秒滑动窗口内预算800,000，超大单请求独占窗口；HTTP429触发65秒全局退避并下调预算。所有等待都持续保留进度心跳。

原模型、请求正文、365份证据包、六项标准和A/B/C规则均不变。108条终态检查点指纹未变，实际A/B已完成响应在禁止HTTP的验证中成功复用。9项修订检查通过。原版脚本和manifest保留；[transport_revision_v2.json](../results/full_tensorscope_v1_20261117/intent_review/transport_revision_v2.json)记录代码指纹、规则和保留项，[effective_protocol.json](../results/full_tensorscope_v1_20261117/intent_review/effective_protocol.json)记录当前调用配置。限流依据参见[阿里官方说明](https://help.aliyun.com/zh/model-studio/rate-limit)。

## 持久化与恢复

- 审核材料：[manifest](../results/full_tensorscope_v1_20261117/intent_review/manifest.json)、[外发清单](../results/full_tensorscope_v1_20261117/intent_review/transfer_inventory.json)、`intent_review/packets/<case_id>.json`。
- 规则与代码快照：`intent_review/protocol.json`、`intent_review/implementation_snapshot/`。
- 请求响应：`intent_review/sessions/<A|B|C>/<case_id>/attempt_*.json`，每次请求前先原子保存账本。
- 终态审核：`intent_review/audits/<case_id>.json`及`intent_review/checkpoints/<case_id>.json`；恢复只复用证据和提示指纹一致且已验证的完成项。
- 每50条一批，共8批，末批15条；逐条保存，约10秒更新总进度。执行证据保持只读，审核是单独的指纹关联层。
- 最终合并输出：`audits_finalized.json`、`per_case_metrics.csv`、`summary.json`、`intent_review/accounting.json`。P仅在全部成功用例有终态审核后发布最终数；明确uncertain不计入P。

## 外发授权与恢复入口

首次启动被自动审批拒绝，要求明确确认365份源/目标代码、输入和运行轨迹外发范围。用户随后已明确授权，凭据见[external_transfer_authorization.json](../results/full_tensorscope_v1_20261117/intent_review/external_transfer_authorization.json)，原拒绝记录保留为历史。已按照授权启动，不需重复确认。恢复入口如下；凭证在隐藏终端输入，不能放入命令或文件：

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 .\tools\full_intent_review.py run --workers 4 --key-prompt
```

恢复使用同一命令，已经验证完成的审核不会重复收费请求。API凭证不会随关机保存，恢复时需再次提供。查看进度使用`full_intent_review.py status`，完成记录校验使用`full_intent_review.py verify`。

离线检查日志：[full_intent_review_tests.log](../results/verification/full_intent_review_tests.log)。
