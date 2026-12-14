# PyTorch #170016 | Cross-framework `Conv2d` differences

[GitHub issue #170016](https://github.com/pytorch/pytorch/issues/170016)

The report describes float32 differences across convolution implementations for two input shapes. The first snippet compares PyTorch and PaddlePaddle directly because the original multi-framework harness imports external backend modules.

```python
import numpy as np
import paddle
import torch

paddle.set_device("cpu")
torch.manual_seed(42)
for name, x_shape, w_shape, pad in [
    ("test474", (1, 384, 13, 13), (256, 384, 3, 3), 1),
    ("test1269", (1, 20, 10, 10), (20, 20, 5, 5), 0),
]:
    x = torch.randn(x_shape, dtype=torch.float32)
    w = torch.randn(w_shape, dtype=torch.float32)
    b = torch.randn(w_shape[0], dtype=torch.float32)
    a = torch.nn.functional.conv2d(x, w, b, padding=pad).numpy()
    inputs = [paddle.to_tensor(t.numpy()) for t in (x, w, b)]
    z = paddle.nn.functional.conv2d(*inputs, padding=pad).numpy()
    print(name, np.max(np.abs(a - z)), np.allclose(a, z, rtol=1e-6, atol=1e-5))
```

<details>
<summary>Original harness with external backend imports</summary>

```python
# error_tests.py
import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import torch
from test_runner import run_test

run_test("test474",
    torch.randn([1, 384, 13, 13], dtype=torch.float32),
    torch.randn([256, 384, 3, 3], dtype=torch.float32),
    torch.randn([256], dtype=torch.float32),
    (1, 1), (1, 1), (1, 1), 1
)

run_test("test1269",
    torch.randn([1, 20, 10, 10], dtype=torch.float32),
    torch.randn([20, 20, 5, 5], dtype=torch.float32),
    torch.randn([20], dtype=torch.float32),
    (1, 1), (0, 0), (1, 1), 1
)
```

```python
# test_runner.py
import torch
import tensorflow as tf
import paddle
import numpy as np
import mindspore
from mindspore import Tensor, context
import mindspore.ops as ops

from backends.pt_conv2d import Conv2D as PytorchConv2D
from backends.tf_conv2d import TFConv2D
from backends.paddle_conv2d import PaddleConv2D
from backends.ms_conv2d import MindSporeConv2D

# MindSpore context
context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

LOG_FILE = "comparison_log.txt"

def log_and_print(message):
    print(message)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(message + "\n")

# Compare framework outputs
def compare_outputs(name, pt_out, tf_out, pd_out, ms_out, skip_tf=False):
    if not skip_tf:
        try:
            np.testing.assert_allclose(pt_out, tf_out, rtol=1e-6, atol=1e-5)
            log_and_print(f"[SUCCESS] {name} PT vs TF matched.")
        except AssertionError as e:
            log_and_print(f"[FAILED] {name} PT vs TF differ: {str(e)}")
    else:
        log_and_print(f"[SKIPPED] {name} PT vs TF skipped due to unsupported group conv.")

    try:
        np.testing.assert_allclose(pt_out, pd_out, rtol=1e-6, atol=1e-5)
        log_and_print(f"[SUCCESS] {name} PT vs Paddle matched.")
    except AssertionError as e:
        log_and_print(f"[FAILED] {name} PT vs Paddle differ: {str(e)}")

    try:
        np.testing.assert_allclose(pt_out, ms_out, rtol=1e-6, atol=1e-5)
        log_and_print(f"[SUCCESS] {name} PT vs MindSpore matched.")
    except AssertionError as e:
        log_and_print(f"[FAILED] {name} PT vs MindSpore differ: {str(e)}")


def run_test(name, input_tensor, weight, bias, stride, padding, dilation, groups):
    print(f"======== {name} ========")

    pt_model = PytorchConv2D(weight, bias, stride, padding, dilation, groups)
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(input_tensor).cpu().numpy()

    input_np = input_tensor.cpu().numpy()

    skip_tf = False
    if groups == 1:
        # TensorFlow
        tf_weight = tf.convert_to_tensor(weight.permute(2, 3, 1, 0).contiguous().numpy())
        tf_bias = tf.convert_to_tensor(bias.numpy())
        tf_model = TFConv2D(tf_weight, tf_bias, stride, padding, dilation, groups)
        tf_input = tf.convert_to_tensor(input_np)
        tf_out = tf_model(tf_input).numpy()
    else:
        tf_out = None
        skip_tf = True

    # Paddle
    paddle.set_device("cpu")
    pd_weight = paddle.to_tensor(weight.numpy())
    pd_bias = paddle.to_tensor(bias.numpy()) if bias is not None else None
    pd_model = PaddleConv2D(pd_weight, pd_bias, stride, padding, dilation, groups)
    pd_input = paddle.to_tensor(input_np)
    pd_model.eval()
    with paddle.no_grad():
        pd_out = pd_model(pd_input).numpy()

    # MindSpore
    ms_weight = Tensor(weight.numpy())
    ms_bias = Tensor(bias.numpy())
    ms_model = MindSporeConv2D(ms_weight, ms_bias, stride, padding, dilation, groups, pad_mode='pad')
    ms_input = Tensor(input_np)
    ms_out = ms_model(ms_input).asnumpy()

    compare_outputs(name, pt_out, tf_out, pd_out, ms_out, skip_tf=skip_tf)
```

</details>
