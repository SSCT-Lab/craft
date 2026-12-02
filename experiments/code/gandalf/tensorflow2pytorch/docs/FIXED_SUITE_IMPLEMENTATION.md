# 固定集合运行实现与审计边界

本实现只新增实验输入整理、外部运行调度、测量和统计代码。`working/Gandalf-tf-pt/` 的353个文件不在本阶段修改；算子函数均由正常包导入后经作者的 `TFInterpreter.get_op_and_shape` / `TorchInterpreter.get_op_and_shape` 调用。运行器不定义 Gandalf 网络、转换规则、MR、奖励或环境。

## 输入如何对齐

原始候选池429条，本轮静态候选81条。`fixed_contracts.py` 审查描述能否用现有原生参数表示：FP32、单个非空张量、无学习状态、最多一百万元素；池化使用channel-last源布局且只处理空间维；归约只接受单个axis；原生reshape/tile/transpose保留batch的限制在选集前检查。没有根据PT输出选集。

`freeze_fixed_suite.py` 复用冻结CRAFT的随机数据生成/TF参数准备方法，固定每条生成seed，独立调用TF，保存具体数组和参考输出。合格45条，排除36条（逐项原因见manifest），覆盖23类算子。为控制试运行成本，按case_index、abstract_op、seed_id排序取前24条，覆盖22类。Exp首个FP32记录在第二个case位置，未进入本轮前24；不会看到结果后换入。整个数组、参数、参考和API文档快照由lock.json封存。

`gandalf_params` 只整理数据：如axis→dim、keepdims→keep_dims、ksize/strides剥离batch/channel、padding转小写。这些字段的逐条依据保存在每个task的schema_evidence中；不推导或补写一个算子的数学实现。`input_shape`按作者接口不含batch。池化以及作者内部含encoder/decoder的高阶归约/tile，采用作者`ModelJSON.dim_convert`常量做输入输出传输；直接axis算子保持原坐标。不能用输出匹配来猜布局。作者解释器返回算子列表时，按原有列表顺序执行，与其PyTorchNetwork逐层执行语义一致。

## CRAFT复用和限制

`fixed_craft.py` 从原始冻结的 `llm_enhanced_compare.py` 提取所需helper及其self方法依赖，方法AST保持原样；不调用原constructor，避免结果目录或文档缓存写回原项目。该提取仅用于CRAFT。Gandalf不做AST提取或重写。

调用对象解析、参数别名/布局转换、随机数据生成和原始提示词均来自冻结CRAFT。控制器只提取原始提示词方法，不载入TF/PT；SUT进程载入实际运行helper。原始提示词后明确追加固定源实验约束：只修复或skip，成功即停，不做新测试变异；源API/描述/具体值及属性完全冻结，目标映射API也冻结，不允许任意Python代码或输出后处理。这与原版同时做repair/mutation的完整模糊测试范围不同，属于当前固定集合比较的边界。

所有张量描述都绑定已保存数组，不因模型返回新描述而重新抽样。只允许参数名和等价表示的调整；改变shape/dtype/axis、非等价padding或目标API的提案记为方法构造失败，保留固定分母与请求成本。CRAFT原始执行器本身用外层既定映射解析目标函数，模型提出换成另一个API不能被视为已被原始执行路径实现。reduce_max与torch.max结构不一致因此不能靠人工新增`.values`后处理消除。

## 测量和阶段

`fixed_sut_worker.py` 在独立CPU进程实际构造/执行两端，保存每阶段wall/CPU、错误、输出结构/dtype/shape/指纹以及具体NPZ。`run_fixed_pilot.py` 用外部监督执行全部任务；单job30秒的限制比单库调用30秒更保守，进程RSS限制4GiB。模型请求超时25秒，单任务360秒、最多3次请求。没有失败扩充或删减N。

原始输出的结构、dtype、shape和值差异均记为不一致。`N_comparable`使用通过源语义门禁的双端执行返回任务数；即使返回结构不同，仍留在该分母中作为不一致。浮点容差为对称的`1e-5+1e-5*max(abs(a),abs(b))`，整数精确比较。独立TF参考同时约束两端。

未插桩性能运行包含每轮启动、输入材料化、构造、执行、模型等待和修复、oracle及关闭的wall时间。阶段CPU不包含解释器启动/控制器CPU，不将它冒充整套CPU；RSS是监督进程周期采样最大值。CRAFT初始和最终结果共享一次实际运行谱系，没有单独测量初始方法的整套wall成本。

覆盖另开进程，严格重放保存的每个尝试，不调用模型；状态、错误和输出指纹必须与性能运行一致。TF 7文件、Keras 15文件、PT 6文件的路径和源码哈希在目标执行前冻结。分别保存全部尝试、有效成对、初始、构造、执行context及原始`.coverage`。未插桩C++/CUDA不报告覆盖。

最初配置的branch_exits字段因空CoverageData未设arc模式被记为0；它不影响冻结的28个文件和行集合。运行覆盖前已用相同文件、相同哈希的静态arc分析补充正确分支分母，保留原配置不覆写。修正和额外10项语义/oracle检查见`measurement_verification.json`；正式统计逐视图核对分母。

该静态分析一度因coverage.py默认数据路径在项目根生成空`.coverage`。已核对其中没有文件/arc记录，将其移入实验结果目录，并将两个静态工具改为`data_file=None`内存模式。处置证据见`static_coverage_relocation.json`；本阶段原CRAFT源文件的哈希复核通过。

## 文件与重放

| 产物 | 用途 |
| --- | --- |
| `inputs/fixed_suite_20261106/{manifest,lock,api_docs}.json`、`arrays/` | 源资格、排除、语义字段依据、真实输入与参考、文档和锁 |
| `configs/fixed_coverage_scope.json` | 预先冻结的库路径和源码哈希 |
| `results/fixed_suite_preparation_20261106/measurement_*.json` | oracle/源锁/覆盖分母验收 |
| `results/fixed_suite_preparation_20261106/runner_preflight/` | 45条工程验收，无模型请求；不合入24条三轮主表 |
| `results/fixed_pilot_20261106/plan.json` | 24条、三轮顺序、请求预算和源/覆盖锁 |
| `results/fixed_pilot_20261106/rep_*` | 请求/响应、尝试、阶段、输出、资源、覆盖精确重放 |
| `results/fixed_pilot_20261106/{summary,case_results,failure_catalog,integrity}.json` | 逐任务对账、主表、失败和源码隔离核验 |

在项目根目录使用以下命令分析已完成数据，不新增模型请求：

```powershell
python -B experiments/craft_vs_gandalf/tensorflow2pytorch/tools/analyze_fixed_pilot.py
```

freeze和measurement准备脚本拒绝覆写已有锁，performance脚本拒绝重复运行已完成campaign。当前工具的任务/结果目录为本次协议固定路径；下一次正式实验需要独立campaign ID与冻结预算，不能混写到本轮。网络沙箱首次中断的campaign已保留在`fixed_pilot_network_blocked_20261106/`，正式性能campaign从新进程重新开始，未混用中断计时。
