# 三组全量对比（2026-11-17）

只比较 CRAFT映射补齐版、CrossProbe Flash自动匹配、CrossProbe BERT复现匹配器诊断。不运行V4迁移。全部新内容在本目录；原p1不覆盖。

方案：[FULL_PLAN.md](docs/FULL_PLAN.md)。匹配限制：[MATCHER_COVERAGE_AUDIT.md](docs/MATCHER_COVERAGE_AUDIT.md)。源预检限制：[SOURCE_PREFLIGHT_NOTES.md](docs/SOURCE_PREFLIGHT_NOTES.md)。

## 已完成准备

- 完整210 API的Flash自动匹配：153个可用映射，33个管线验证失败，0个基础设施pending；原12决定完全复用。33项包括文档收录/表示限制，不能统称语义错误。
- BERT使用原冻结108行映射、原权重和阈值，不重新训练。
- 36条p1任务的源、算法、配置及逐API上下文全部相容，正式运行会转引用复用，包含失败终态，不仅复用成功项。
- 源端正在逐条检查原1053个ID。`data/progress.json`是最近进度，`state/cases`每条原子保存，`state/events.jsonl`逐条落盘。完成后固定共同分母。

## 执行与恢复

以下命令在本目录运行。密钥由专用进程环境变量注入，勿写入文件或命令行参数。

```powershell
$pythonRuntime = 'D:/anaconda3/envs/tf_env/python.exe'
& $pythonRuntime -B -X utf8 code/prepare_full.py --all --batch-size 50 --workers 4
& $pythonRuntime -B -X utf8 code/run_full.py --phase verify
& $pythonRuntime -B -X utf8 code/run_full.py --phase run --run-name f1 --max-batches 1
# 同一个run续跑，已完成终态自动跳过：
& $pythonRuntime -B -X utf8 code/run_full.py --phase run --run-name f1 --resume
```

每批50条合格源用例、2个并发case。每条任务有独立尝试目录和终态，实时写事件、请求账本、代码、执行结果及进度。中断可从同一个run恢复；已完成付费回复按请求哈希重放，未知请求保留pending_reconciliation，不盲目重发。

运行后关注 `results/f1/progress.json`、`summary.json`、`heartbeat.json`、`events.jsonl`、`batches` 和任务目录`t`。`summary.json`只对三组均有终态的case统计中间配对指标；P未审完明确pending，不能当作最终意图保持数。
