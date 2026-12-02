# TensorScope 的 PyTorch → TensorFlow 适配

导出实际冻结的 PyTorch 源调用到 ONNX，读取节点和外部签名，再转换为 TensorFlow 冻结 GraphDef。目标进程加载图并执行原生 TensorFlow 计算。约束记录包括冻结、ONNX 和 TensorFlow 三端的输入 dtype、rank、shape 与 Z3 交集。内部 kernel 断言属于当前约束来源未建模的部分，记录明确列出。

旧 TensorScope 方向的 Python 环境提供 PyTorch、TensorFlow、ONNX、onnx2tf 和 Z3。额外两个依赖安装到本目录的 `.deps/`。验证所用版本为 ONNX 1.19.0、onnx2tf 1.28.8、tf_keras 2.20.1、Z3 4.12.2.0。 [额外依赖](configs/requirements.reverse.txt) · [sng4onnx 1.0.4](https://pypi.org/project/sng4onnx/1.0.4/) · [LiteRT 2.1.4](https://pypi.org/project/ai-edge-litert/2.1.4/)

固定输入的证据包括实际 ONNX 图、联合约束、转换后的 TensorFlow 图指纹、TensorFlow 执行轨迹和数值诊断。转换器对图的改写和输出布局由实际目标证据接受意图审查。 [共同比较](../../pytorch2tensorflow_comparison/README.md) · [转换代码](code/convert.py)

`onnx2tf` 1.28.8 的 Conv 分支要求外部卷积权重和偏置以 ONNX 常量提供。适配仅在张量只用于卷积参数位置时，将现有冻结字节绑定为 initializer。原始 ONNX、绑定后的 ONNX 及权重指纹均保存。空间算子在确认发生通道末尾布局转换时按原 ONNX 签名转回。
