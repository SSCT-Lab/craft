# CRAFT V3：仅补跑八个 segment 用例

本版本修复 `segment_mean/segment_sum` 中 Python list `segment_ids` 的参数适配，以及冻结 BF16 `segment_sum` 的累加舍入语义。原 r1 的代码、源数据和终态保持冻结。范围严格由 r1 终态筛选：`S=false` 且 API 为这两个 segment 方法，并再次核验旧 F1 也为 `S=false`，共八个原始用例。r1 成功用例、其他失败用例、CrossProbe 均不执行。

`code/run_segment_retry.py` 私有载入冻结 v2 runner，复用其单任务状态、累积请求预算、缓存恢复、原子发布及终态锁。子进程私有载入冻结 v2 adapter，仅把 numeric 模块替换为本目录的 `mapping_v3.py`；v2 文件均不改。worker 仍使用 group `craft_fixed_v2`，campaign 和配置单独记录 V3 variant。

模型、temperature、修复与fuzz次数沿用 v2：`qwen-plus-2025-12-01`、0、3、3。每任务最多14次HTTP请求及100万记账token，整个八例上限112次及800万token；2个worker，每批最多50例。日志、请求、预算预留、每任务终态和源四文件锁均继续保留。输入文档沿用冻结 v2 文档；新 mapping metadata 只更新两个 segment API，worker 所需文件名保持 `inputs/mapping_v2.json`。

构建顺序（Python 使用 `D:/anaconda3/envs/tf_env/python.exe -B -X utf8`）：

1. 运行本driver的 `--prepare`，派生八例清单、配置、映射信息与源锁。它额外核验实际 `source.py/source.npz` 中 `data/segment_ids` 角色，BF16 比较使用声明dtype对应的RNE存储。
2. 映射实现的 TF 离线数值 QA 完成后，运行 `--validate`。八个 child worker 仅使用 fake client，显式封锁socket连接；再独立执行八份导出的目标程序，并检查目标与实际源角色相同。该验证产物不计正式 S/P。
3. `--freeze --mapping-qa <通过的映射QA报告.json>` 冻结新代码、配置、输入、数值QA、集成验证，以及继承的v2依赖与选中r1终态。READY只在所有离线验证通过且文件哈希仍相同时生成。
4. 正式运行由主任务在准备完成后启动，默认新目录 `v3/runs/r2`；中断后使用 `--resume`。不得把离线验证目录当作正式结果。

本driver只报告本轮 `S/8` 和待独立审查的 P。V3仅能替换这八个仍失败用例的结果；r1终态不改。跨版本最终汇总由主任务另写，并明确标记版本来源，不能把它称作完整全量V3重跑。数值QA通过不直接授予 P，通过运行也不直接授予 P。独立审查工具可复用冻结 v2 `review_retry.py` 的 exporter，将其 ROOT 指向本目录并对 `runs/r2` 操作。
