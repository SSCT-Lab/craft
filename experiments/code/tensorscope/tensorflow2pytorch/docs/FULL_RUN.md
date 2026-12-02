# TensorScope 全量 TF→PyTorch：分批与断点恢复

2026-11-18更新：全量迁移及意图审核均已完成，N=805、S=375、成功率46.58%、Qwen辅助确认P=343。[最终报告](../results/full_tensorscope_v1_20261117/FULL_REPORT.md)和[审核后的1053条联合索引](../results/full_tensorscope_v1_20261117/case_index.reviewed.csv)为当前结果。下方命令保留用于历史恢复；已完成运行无需重新启动迁移。原`case_index.csv`为审前执行快照，最新意图标签见联合索引、`audits_finalized.json`及`summary.json`。

2026-11-17 用户已授权启动TensorScope全量，CRAFT全量由其他项目承担。本入口独立执行TensorScope，不等待CRAFT结果，也不调用CRAFT修复、变异、模型或目标方法。

## 固定范围

- 原始集合1053条、210个TF API；沿用本实验冻结的source-only清单。
- 复用V2小批量全部12条，包括10条可执行和2条方法失败，以及已有意图核验；不重新运行它们。
- 剩余1041条按原始清单顺序分为21批，每批50条，末批41条。单任务串行，避免与其他全量项目争用大量CPU。
- TensorScope方法代码、框架版本、输入上限与目标60秒时限沿用小批量。新入口只增加源端准备、调度、持久化与恢复。
- CRAFT比较版本仍为映射补齐版。获得其他项目全量结果后按case_id、随机种子、实际输入数组指纹和源调用语义配对，不能仅按API名称配对。

## 落盘与恢复依据

结果目录为`results/full_tensorscope_v1_20261117/`。

| 位置 | 用途 |
|---|---|
| `campaign.json`、`universe.source_only.jsonl` | 固定任务、协议、版本和来源指纹 |
| `implementation_snapshot/`、`source_support/` | 方法与中立源输入准备代码快照 |
| `checkpoints/<case_id>.json` | 一条原始任务的原子完成标记及文件指纹，是恢复依据 |
| `cases/<case_id>/` | 冻结源输入、预检日志、各次尝试、方法结果及待审证据 |
| `cases/<case_id>/source_ready.json` | 源准备已完成；中断后可继续使用冻结输入 |
| `cases/<case_id>/method_attempt_*/` | 保留未完成/完成尝试，不覆盖旧产物 |
| `events.jsonl` | 启动、每条开始/完成、批次完成、异常事件；写入后flush/fsync |
| `progress.json`、`PROGRESS.md` | 约10秒心跳、当前任务、计数和暂态指标 |
| `case_index.csv` | 从逐条checkpoint重建的唯一任务索引 |
| `batches/batch_*.plan.json`、`batch_*.complete.json` | 批次计划和完成校验 |
| `controller_launches/<启动时间_标识>.{stdout,stderr}.log`、`latest_launch.json` | 每次后台启动独立日志和启动回执；实际总控PID以`controller.json`为准 |
| `controller_revision_v2.json`、`implementation_snapshot/full_tensorscope_controller_v2.py` | 2026-11-17归档边界修正、8项回归结果及完成项保留指纹；方法代码与执行规格未改变 |

完成标记通过临时文件、fsync和原子替换写入。恢复时逐一验证完成项指纹，成功和失败均跳过；不会只复用成功项。中断当条保留旧attempt，必要时只补跑该条。源输入已冻结时继续使用原输入，不重新采样。

OS文件锁阻止两个总控同时操作同一运行。若总控中断但原case worker仍存活，新总控会等待其完成，避免重复执行。异常且没有完成标记时总控保存attention.json并停止，已完成任务不丢失；排查后用resume继续，不自动无限重试。

## 命令

在本实验目录使用`.venv/Scripts/python.exe`。首次初始化只读复用12条并生成全量计划：

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 .\tools\full_tensorscope.py init
```

启动或恢复，默认自动连续处理后续所有批次：

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 .\tools\full_tensorscope.py run --resume
```

只补完一批后停下可加`--max-batches 1`。查看进度并校验已完成证据：

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 .\tools\full_tensorscope.py status --verify
```

在批次边界停止：`full_tensorscope.py stop`。立即停止并保留当前attempt：`full_tensorscope.py stop --now`。下一次`run --resume`清除停止标记后续跑。

后台启动使用`tools/start_full_tensorscope.ps1`，窗口隐藏，PID与日志保存在运行目录。日志和checkpoint独立于当前聊天窗口，不依赖会话保留终端输出。

```powershell
& .\tools\start_full_tensorscope.ps1
```

后台任务会连续完成21批；每批50条是归档边界，不要求人工逐批启动。若异常停机，先检查`progress.json`、`attention.json`与当前case的`controller_attempt_*/stderr.log`，处理后用相同入口恢复。任务不会在没有完成标记的情况下虚记成功，也不会无限自动重试工程异常。

## 指标解释

原始1053条均保留明确处置记录。源端无效/预期异常、资源上限和源输入准备能力限制单独记录，不能把它们混成TensorScope目标失败。当前统计同时展示已处理原始数、已处理源端有效数、源端排除和准备待复核数；全部源资格明确后才给出最终分母N。

S基于实际PyTorch执行；数值一致性为诊断，不作为S/P硬门槛。运行中S/N是**暂态值**。小批量P=10直接复用；新增可执行目标的意图保持标为pending，保存六项审查所需的源调用、输入、转换图、约束和ATen轨迹，不将待审当成最终P=0。后续Qwen Plus辅助核验可按批使用这些证据，模型请求不属于TensorScope迁移方法执行。

本阶段仅产出TensorScope全量记录。完整两方法对比需等其他项目CRAFT结果就绪、核对输入与分母后另行汇总，不触发本项目CRAFT全量。
