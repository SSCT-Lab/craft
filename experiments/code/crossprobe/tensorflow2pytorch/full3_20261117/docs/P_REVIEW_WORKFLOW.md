# 全量新增目标的 P 指标复核

`code/export_review_batches.py` 只整理真实终态证据、校验并合并审查者写出的决定。它不调用模型、不执行目标程序，也不根据输出相等或算子名称自动判定 `preserved`。

## 导出待审证据

在实际 full run 的 `campaign.json` 和终态记录出现后运行。下面以 `results/f1` 为例，若实际运行名不同，应替换该目录。

```powershell
D:\anaconda3\envs\tf_env\python.exe D:\graduate\DFrameworkTest\experiments\craft_vs_crossprobe\tensorflow2pytorch\full3_20261117\code\export_review_batches.py --run D:\graduate\DFrameworkTest\experiments\craft_vs_crossprobe\tensorflow2pytorch\full3_20261117\results\f1 export --batch-size 50
```

最新快照位置记录在实际 run 的 `review_batches/latest_export.json`。证据按原始 case 顺序划分 50-case 批次，再按源 API 分组，存放在 `review_batches/exports/<snapshot_id>/batch_000/<source_api>/`。批次边界不会因为先后完成的目标数量而改变。

每个 `evidence_bundle.json` 包含原始源卡、源端四份文件的路径与哈希、真实选中目标和统一执行器目标副本、实际运算轨迹、stdout/stderr、执行元数据及对应哈希。三个组标识完整保留：

- `craft_completed_map`
- `crossprobe_qwen_auto`
- `crossprobe_bert_v3_diagnostic`

仅导出尚待审查或存在分歧的可执行 audit；同一 case 其他组尚未完成时，已经可执行的目标也可以先审查。已经达成一致或完成独立裁决的 p1 转引用不会重复派发。以前的导出快照保持不变。

## 独立填写决定

每个 bundle 同目录有 `reviews_to_fill.json`。模板标签和六项 checklist 都为空，不能直接当作完成的审查记录导入。两位审查者分别读取源卡、冻结数据、目标实现与实际轨迹，不查看对方已经填写的标签。

审查项沿用 `intent.py` 的六项规则：核心运算、张量数据与结构、参数、边界条件、性质/断言、无绕过。每项只能填写 `pass`、`fail`、`not_applicable` 或 `uncertain`。`preserved` 要求各项为通过或不适用，核心运算与无绕过必须通过；`changed` 至少包含一项具体失败。未保存于结构化种子中的原始断言不能凭空补成要求。

审查者需填写真实身份和 `reviewer_kind`（`human` 或 `independent_agent`）、标签、逐项结论、具体理由，以及实际源程序、选中目标、运行 trace 等证据路径。保留模板中的 bundle 路径和哈希后，导入时还会核对该快照及其全部引用证据没有改变。

## 按批次合并

将审查者独立填写的 JSON 保存为新文件，然后导入：

```powershell
D:\anaconda3\envs\tf_env\python.exe D:\graduate\DFrameworkTest\experiments\craft_vs_crossprobe\tensorflow2pytorch\full3_20261117\code\export_review_batches.py --run D:\graduate\DFrameworkTest\experiments\craft_vs_crossprobe\tensorflow2pytorch\full3_20261117\results\f1 merge --decisions D:\path\to\authored_reviews.json
```

决定追加到本轮 `reviews.csv`。旧行、自定义列及既有 verifier 元数据保留；修改前的审查表会按哈希归档，导入记录与完整作者数据保存在 `review_imports/`。同一审查者重复提交同一决定是幂等操作；同一审查者对同一 review_id 提交冲突决定会被拒绝，不会覆盖旧标签。p1 的原审查表只读引用。

两位初审者有分歧时，由第三位不同的审查者独立裁决，使用同一导入命令并加 `--adjudication`。裁决写入本轮 `adjudications.json`；工具会验证已有至少两位不同初审者存在分歧，且裁决者未参与初审。

导入后再通过 `run_full.py` 的 summarize 阶段更新汇总。审查工具本身不覆盖 `summary.json`、既有审查快照或方法结果。尚待审查或未裁决分歧的 P 不能作为最终结果。

实现与测试已冻结：`test_review_export.py` 的 10 项测试覆盖未配对终态导出、三组身份保留、50-case 边界、p1 去重、证据篡改检测、同批/跨批幂等与冲突拒绝、自定义元数据保留及第三方裁决。
