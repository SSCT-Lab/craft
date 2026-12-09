# CrossProbe Flash 意图复核 · tf.clip_by_value

| 项目 | 归档记录 |
| --- | --- |
| 方向与源用例 | TensorFlow → PyTorch，`tfpt-5e21b26016dfb6ac`，正式实验用例索引 `24` |
| 审核对象 | Flash 对齐后生成并实际执行的单次翻译候选。 |
| 正式结果 | `S=1`，`P=0`，最终标签 `uncertain`。方法状态为 `generated` |
| 原评审 ID | `591d10373508a8545ba62b9f` |

## 原始用例和迁移目标

原始用例描述为“张量最小值和最大值边界测试”。结构化种子索引为 4，随机种子为 `1599527772`，来源文件名为 `math_ops/clip_ops_test.py`。实际冻结程序将三个 `float32[2,3]` 张量 `input_0`、`input_1`、`input_2` 分别用作 `x`、下界和上界，执行裁剪，并记录执行完成和返回类型。冻结程序无额外属性断言，种子描述只写了边界测试。

Flash 把 `tf.clip_by_value` 匹配到 `torch.clamp`。生成的目标程序直接读取源输入 NPZ，把三块数组转为 PyTorch 张量，分别作为 `x`、`min`、`max`。目标在 CPU 上完成执行，退出码为 0，轨迹记录一次 `aten.clamp.Tensor`。调用参数的三块张量指纹分别与原冻结输入一致。

下面的 Python 重现了冻结源程序和被审核目标的完整计算。输入已逐值内嵌，可以直接查看或复制到实验环境运行。原实验从 NPZ 读取这三块数组，此处以等值的 float32 数组构造替代文件读取。

```python
import numpy as np
import tensorflow as tf
import torch

x = np.array([
    [-0.7348232269287109, -0.8209195137023926, -1.3073910474777222],
    [-0.8839659094810486, -0.6744747161865234, -0.07470424473285675],
], dtype=np.float32)

lower = np.array([
    [1.0328081846237183, 2.0762205123901367, 0.24956905841827393],
    [-0.06230838596820831, -0.4098401665687561, 0.4130290150642395],
], dtype=np.float32)

upper = np.array([
    [0.7167909145355225, 0.06431826204061508, -0.28253641724586487],
    [-0.04905823618173599, 0.408381849527359, -0.7611558437347412],
], dtype=np.float32)

# TensorFlow 源程序
with tf.device("/CPU:0"):
    source_result = tf.clip_by_value(
        tf.convert_to_tensor(x, dtype=tf.float32),
        clip_value_min=tf.convert_to_tensor(lower, dtype=tf.float32),
        clip_value_max=tf.convert_to_tensor(upper, dtype=tf.float32),
    )

# CrossProbe Flash 实际执行的候选
target_x = torch.as_tensor(x, dtype=torch.float32, device="cpu")
clip_value_min = torch.as_tensor(lower, dtype=torch.float32, device="cpu")
clip_value_max = torch.as_tensor(upper, dtype=torch.float32, device="cpu")
flash_result = torch.clamp(target_x, min=clip_value_min, max=clip_value_max)

print("TensorFlow:", source_result.numpy())
print("CrossProbe Flash:", flash_result.numpy())
```

## 冻结输入和输出对照

坐标从 0 开始。表中数值保留 9 位小数。TensorFlow 源输出与同一冻结用例的归档输出一致，PyTorch 目标输出取自原生执行轨迹。已在 Python 3.10、NumPy 1.26.4、TensorFlow 2.20.0 和 PyTorch 2.7.1+cpu 环境下用冻结输入复算。

| 坐标 | 输入 x | 下界 | 上界 | TensorFlow 源输出 | CrossProbe Flash 目标输出 | 下界大于上界 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| (0, 0) | -0.734823227 | 1.032808185 | 0.716790915 | 1.032808185 | 0.716790915 | 是 |
| (0, 1) | -0.820919514 | 2.076220512 | 0.064318262 | 2.076220512 | 0.064318262 | 是 |
| (0, 2) | -1.307391047 | 0.249569058 | -0.282536417 | 0.249569058 | -0.282536417 | 是 |
| (1, 0) | -0.883965909 | -0.062308386 | -0.049058236 | -0.062308386 | -0.062308386 | 否 |
| (1, 1) | -0.674474716 | -0.409840167 | 0.408381850 | -0.409840167 | -0.409840167 | 否 |
| (1, 2) | -0.074704245 | 0.413029015 | -0.761155844 | 0.413029015 | -0.761155844 | 是 |

两侧结果只在下界大于上界的 4 个坐标不同，最大绝对差约 **2.01190225**。归档的 TensorFlow API 说明要求下界小于或等于上界，才能得到正确的裁剪结果。本次 TensorFlow 实现先逐元素取输入和上界的较小值，再与下界取较大值，因此在这 4 个坐标输出下界。PyTorch 的文档规定下界大于上界时输出上界，实际目标轨迹也记录了上界。

## 原评审理由

- 初审 1 确认三个冻结张量的形状、值和参数角色均保留，目标确实执行了原生裁剪。由于 6 个坐标中有 4 个下界大于上界，超出 TensorFlow 文档给出的正确裁剪范围，因此将核心运算和边界条件都判为 `uncertain`。
- 初审 2 认可目标执行了对应的张量裁剪，将核心运算判为 `pass`。原值和参数没有被替换，但双方对反转区间的处理不同，既有材料不足以确认边界语义是否保留，因此将边界条件判为 `uncertain`。
- 两份初审都认为实际用例无额外的属性断言，总体结论都为 `uncertain`。正式结果直接采用一致标签。

## 人工审批

人工复核时，请结合源用例描述、实际调用和逐元素输出，判断上下界反转时源端的行为是否属于该用例要保留的测试意图，并在结论中说明哪项证据支持你的判断。

六项均填 `pass`、`fail`、`not_applicable` 或 `uncertain`。所有适用项通过才可判 `preserved`，核心运算和无绕过必须通过。有明确失败项判 `changed`。没有明确失败但关键证据不足时判 `uncertain`。

| 检查项 | 初审 1 | 初审 2 | 人工判定和依据 |
| --- | --- | --- | --- |
| 核心运算 | `uncertain` | `pass` | |
| 张量数据与结构 | `pass` | `pass` | |
| 参数 | `pass` | `pass` | |
| 边界条件 | `uncertain` | `uncertain` | |
| 属性与断言 | `not_applicable` | `not_applicable` | |
| 无绕过 | `pass` | `pass` | |

- 审核人及日期：user，2026-12-10
- 最终标签（`preserved` / `changed` / `uncertain`）：`preserved`
- 判定理由及关键证据：用户明确指认这两个 case 均为保留；未提供新的逐项技术理由。

## 最终裁决来源

用户在提供此材料后明确要求：“这两个case是保留的，改一下”。整体最终标签为 preserved，原 uncertain 及数值不一致的执行事实保留为历史记录。六维检查未提供，未补造 pass/fail。
