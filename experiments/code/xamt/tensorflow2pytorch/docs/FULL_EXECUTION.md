# XAMT全量运行与断点续跑

用户已于2026-11-17确认开启本次XAMT全量，本次不启动CRAFT。继续使用小批量已经冻结的2025论文补齐适配方法、匹配结果、输入值及参数，不重新运行匹配或修复方法来改变对照。

## 范围与复用

- 原始语料1053条的处置全部保留；本次正常执行主分母为原有805条。
- 原12条pilot全部处于该集合内，逐条核对源用例、四类fixture哈希、所选匹配和生成目标代码哈希后，复用其执行终态和已审查意图。不重跑这些目标，不重复调用其Qwen审查。
- 新处理任务为793条。无匹配/不支持也是完成的任务终态，不能从805的分母中删去。
- CRAFT的其他项目负责其全量执行及审查。本运行器不存在CRAFT执行路径；外部CRAFT的P是否齐备只影响最终配对汇总，不阻挡XAMT独立完成。

## 新运行器的职责

入口为`code/run_full.py`，记录工具为`code/checkpoint_store.py`。它们只增加调度、落盘和恢复，实际转换仍调用已通过pilot的`xamt_adapter.render_target`，实际执行仍用同一个`execution.execute_target`，意图证据仍用相同`intent`模块。

原pilot的总代码锁包括旧的一次性运行脚本，新增断点工具会改变总文件清单。因此本次分开记录：

1. **方法锁**：转换、匹配、目录恢复、方差/检测、执行、意图模块和原协议，必须逐文件与已审查pilot相同；源数据/匹配/模型工件锁也必须相同。
2. **运行设施锁**：本次新增调度器、断点存储、测试和配置另行冻结到全量campaign。后续恢复时不得悄悄改设施或数据；有变化则拒绝恢复并保留原记录。

已有pilot结果还需生成代码哈希逐条核对，不能仅凭case ID相同就复用。此操作不执行目标框架。

## 断点与日志

运行目录为`results/full_v1_20261117/`：

| 文件 | 内容与更新时机 |
| --- | --- |
| `campaign.json`、`snapshot/` | 不变的805个ID、批次边界、方法/设施/数据锁和代码快照 |
| `tasks/<id>/terminal.json` | 每条唯一权威终态；临时文件写完并fsync后原子替换 |
| `tasks/<id>/attempts/0001/` | 单次匹配、源case、目标代码、执行JSON、stdout/stderr与trace；重试使用新编号、不覆盖旧尝试 |
| `progress.json` | 每条完成后及每10秒心跳原子更新：完成/待运行、当前S、待审P、运行中的ID及复用数量 |
| `events.jsonl` | 每条开始/提交、批次开始/结束、恢复和心跳，追加后flush/fsync |
| `batches/batch_001.json`等 | 每50条一个固定批次摘要，最后一批5条，共17批 |
| `records.json`、`audits.json` | 批次结束时重建的总表；中断时由单条权威终态恢复，不依赖总表是否最新 |
| `reviews_template.csv` | 尚未完成审查的可运行结果，不覆盖已有审定标签 |

运行未完成时，`migration_success_rate`和最终P保持null，避免把待运行任务当失败。`S_completed`是目前已完成中的可运行数量，`P_confirmed_lower_bound`保留复用或后续审查确认的下界。

## 恢复规则

- 已有完整terminal且输入/方法/证据校验一致：直接跳过，不再执行。
- 子进程已经完成并写出完整`execution.json`，但协调器尚未来得及提交terminal：根据目标代码哈希恢复，避免重复执行。
- 只有部分日志或未完成执行JSON：保留attempt原件，只为这一条新建attempt重试，不重跑其他任务。
- 通过操作系统锁阻止同一运行目录同时启动两个worker；旧PID文件不会造成永久死锁。
- 对中断遗留的子进程，必须同时核对PID、创建时间和本attempt的`_execute.py`命令路径后才清理，不能只按PID终止其他进程。
- 基础设施错误会中止并保留断点，不冒充方法失败。正常目标异常/超时依既定S定义记录为该任务不可运行。

新增9项合成恢复测试已经通过；连同原有检查共43项。覆盖已完成任务不重复、执行完成但未提交的恢复、仅重试中断单条、证据篡改拒绝、批次续跑、OS锁释放、残缺日志末行及独立审查覆盖层不改执行终态。这些测试不执行真实语料或CRAFT。

## 命令

以下均从仓库根目录运行。首次初始化验证兼容性并导入12条pilot，只做记录复用：

```powershell
& 'D:/anaconda3/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/code/run_full.py init --run-name full_v1_20261117 --batch-size 50
```

先完成一个尚未完成的50条批次：

```powershell
& 'D:/anaconda3/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/code/run_full.py run --run-name full_v1_20261117 --max-batches 1
```

继续所有剩余批次，或中断后使用同一命令恢复：

```powershell
& 'D:/anaconda3/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/code/run_full.py run --run-name full_v1_20261117
```

读取进度不会执行任何方法：

```powershell
& 'D:/anaconda3/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/code/run_full.py status --run-name full_v1_20261117
```

全量目标执行本身不调用远程模型。12条pilot已有审查继续复用；其余可运行结果需新的独立P审查，不能自动判preserved。历史外传授权明确限定为6条pilot最小材料，本次全量材料的发送在整理成可审阅的最小包后另行处理，不向外部模型上传完整程序、密钥或本地路径。

## 本次全量状态与意图审查恢复

805条已全部提交终态；复用12条pilot，新处理793条。新调用目标框架253次，连同pilot的6次已有目标执行，共259条实际进入执行；251条可运行。其余542条无匹配、4条参数绑定不支持、8条目标运行失败，均留在805的分母内。17个批次覆盖恰好805个不同ID。首批完成后的58份终态（含先行导入的pilot）在后续恢复执行后哈希保持不变。

用户已于2026-11-17明确回复“允许发送全量最小材料，完成P审查”。授权记录为`results/full_v1_20261117/full_review_approval.json`，对应245个最小包的冻结清单；不修改全量campaign冻结时的设施配置。Qwen使用`qwen-plus-2025-12-01`，每条两个独立上下文，标签不同时第三上下文仲裁。

初轮审查抽查发现模型混淆`operations`中的ATen内部辅助输出与`expected_api_calls`中公开API的实际返回值。v2澄清轨迹语义后，仍发现理由将输入形状误引为输出形状。前两轮各50条的原始请求和审查保留在`intent_reviews/`、`intent_reviews_v2/`，只作被替代的质量诊断记录。

v3只保留实际观测的公开API调用、输入和返回，去除内部ATen辅助输出及深度截断的嵌套值，保留shape/dtype/hash/preview；重复输出rank及shape，避免输入/输出混读。但抽查仍发现其将源文字描述与实际fixture之间原本就有的差异归因为迁移错误，故v3的首50条诊断也保留并排除出最终P。

v4参照视图沿用公开API边界，进一步排除未实现的文字描述，明确以共同的实际可执行冻结源及输入为参照，不能要求目标修复源fixture已有的域/值差异。原最小包3,463,482字节，v4共1,727,028字节（含通用解释说明），不新增私密数据类别。构造器为`prepare_materialized_review.py`和`prepare_public_review.py`，原包→视图的逐条相等关系、哈希和授权链可验证。

v4初审中少量JSON先写出标签，再在理由中自我修正，造成理由与字段矛盾，故初审也不进入主P。最终v4.1保持同一证据和六维标准，输出强制“简洁最终理由→checklist→标签”，响应上限4000 token，校验理由长度不超过1600字符。两条格式诊断通过后，对245条新增可运行用例统一取得两份新的最终审查；两条诊断结果直接复用。最终目录为`intent_reviews_final/`，原1～4轮全部保留且不混选有利标签。仲裁仅看原始证据，不看前两份结论。旧pilot已有6条审查也直接复用。LLM审查仍有误判风险，不等同于人工金标或形式化证明。

从仓库根目录，每次审查至多50条尚未完成的新增用例：

```powershell
& 'D:/anaconda3/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/results/full_v1_20261117/audit_full_final.py review --workers 8 --max-cases 50
```

取消`--max-cases 50`则完成余下全部。最终审查的自动分批入口为同目录`continue_final_intent_batches.py`，每批至多50条，批次和控制台日志在`intent_batches_final/`，每次均跳过已审定结果。恢复时运行该入口即可。

密钥只从`DASHSCOPE_API_KEY`读取，不写入材料和日志。每份请求、原始响应、校验后的审查及单条最终标签分别落盘；若响应已保存而父进程未完成提交，恢复时直接解析已保存响应，不重复请求。最终阶段心跳为`intent_review_progress_final.json`，覆盖层为`audits_finalized_final.json`。全部结束后由`finalize_reporting.py`核算并发布到标准`intent_review_progress.json`和`audits_finalized.json`，生成报告及配对数据；不会改写805份执行终态。原生执行的`remote_model_requests=0`只描述执行worker，实际审查请求数和token数另行核算，包含所有保留的初审/诊断请求。
