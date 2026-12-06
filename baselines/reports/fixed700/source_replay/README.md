# 冻结源样例本机重放

700/700 个原始 PyTorch 源样例在本机 CPU 环境执行成功，未修改输入、源程序或队列。环境为 PyTorch 2.7.1、NumPy 1.26.4、macOS ARM64。该核查只验证源端，不作为 baseline 的 S 或 P。

与发布的存档输出比较，695 例数值一致，4 例比较不可用，1 例数值不同。比较不可用的是两个 `torch.conj` 和两个 `torch.use_deterministic_algorithms` 样例，均缺少源存档输出。不同的是 `torch.empty_strided` 样例 `pttf-ab85e3bb64a1ffea`，其未初始化内存内容不应被当作跨运行数值等价性依据。

`summary.json` 是运行原始汇总；`case_results.json` 保存逐例轨迹及数值诊断；`diagnostic_audit.json` 汇总非一致项。`protocol.json` 固定执行器、源索引哈希、超时和容差。`evidence.tar.gz` 包含逐例执行日志、轨迹及输出，`evidence_manifest.json` 映射原始路径并记录全部 SHA256。源 fixture 使用 `experiments/data/pytorch/` 的公开文件，不在证据包内重复。

在仓库根目录验证：

```sh
python -m baselines.fixed700_evidence verify --output baselines/reports/fixed700/source_replay
```
