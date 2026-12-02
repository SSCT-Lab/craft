# CRAFT 与 CrossProbe 的 PyTorch → TensorFlow 适配

两个 CrossProbe 版本分别使用 Flash 自动匹配和手动复现 BERT 匹配器。两者各自从公共 API 文档得到方向专用匹配决策，随后用 Qwen Plus 单次生成目标程序。手动复现版本复用冻结的本地 `bert-base-uncased` 微调权重、向量和已审同名锚点，并在 TensorFlow 目标池重新计算分数。 [共同协议与运行入口](../../pytorch2tensorflow_comparison/README.md)

CRAFT 继续使用 `component/data/api_mappings_final.csv`。旧 `pt_tf_test` 逐字段读取 argVS，顶层描述符转张量，未知 dtype 回落到 float32，变长参数路径提前返回而丢失其余参数，类检测依赖名称大写。反向版本参考 `tf_pt_test` 的固定输入、实际原生执行、参数与布局适配，以及旧全量对比的选定候选和审查规则。它复用共同物化器，按实际 `nn.Module` 判断、保存状态及 forward 输入，用原始输入对每个目标候选做验证。

CRAFT 先尝试原映射上的本地绑定，结构或执行不符时最多修复三轮。原始用例统计第一个可执行目标。数值诊断驱动修复与 fuzz，匹配通过后按 `3 − 修复轮次` 执行离线验证过的形状保持值变异接口。后代保留独立的输入指纹和执行记录。

各方法的产物分别留在 `results/<运行名>/craft/`、`crossprobe_flash/` 和 `crossprobe_bert/`。 [CRAFT 适配器](code/craft_adapter.py) · [CrossProbe 适配器](code/crossprobe.py)
