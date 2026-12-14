# PaddlePaddle #76819 | CPU `Conv2D` output differences

[GitHub issue #76819](https://github.com/PaddlePaddle/Paddle/issues/76819)

Three convolution configurations compare identical weights, biases and inputs across PaddlePaddle and PyTorch. The reported outputs differed beyond the specified tolerances.

```python
import torch
import paddle
import numpy as np

def run_conv_test(name, input_tensor, weight, bias, stride, padding, dilation, groups):
    print(f"\n======== {name} ========")

    # PyTorch Conv2D
    pt_conv = torch.nn.Conv2d(
        in_channels=weight.shape[1],
        out_channels=weight.shape[0],
        kernel_size=weight.shape[2:4],
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=True
    )
    with torch.no_grad():
        pt_conv.weight.copy_(weight)
        pt_conv.bias.copy_(bias)
        pt_out = pt_conv(input_tensor).cpu().numpy()

    # Paddle Conv2D
    paddle.set_device("cpu")
    pd_conv = paddle.nn.Conv2D(
        in_channels=weight.shape[1],
        out_channels=weight.shape[0],
        kernel_size=weight.shape[2:4],
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups
    )
    with paddle.no_grad():
        pd_conv.weight.set_value(weight.numpy())
        pd_conv.bias.set_value(bias.numpy())
        pd_out = pd_conv(paddle.to_tensor(input_tensor.numpy())).numpy()

    # Compare
    try:
        np.testing.assert_allclose(pt_out, pd_out, rtol=1e-6, atol=1e-5)
        print(f"[SUCCESS] PyTorch vs Paddle match.")
    except AssertionError as e:
        print(f"[FAILED] PyTorch vs Paddle differ:\n{e}")


# ==== Test Cases ====

run_conv_test(
    "test406",
    torch.randn([1, 3, 224, 224], dtype=torch.float32),
    torch.randn([64, 3, 11, 11], dtype=torch.float32),
    torch.randn([64], dtype=torch.float32),
    stride=(4, 4), padding=(2, 2), dilation=(1, 1), groups=1,
)

run_conv_test(
    "test474",
    torch.randn([1, 384, 13, 13], dtype=torch.float32),
    torch.randn([256, 384, 3, 3], dtype=torch.float32),
    torch.randn([256], dtype=torch.float32),
    stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=1,
)

run_conv_test(
    "test1269",
    torch.randn([1, 20, 10, 10], dtype=torch.float32),
    torch.randn([20, 20, 5, 5], dtype=torch.float32),
    torch.randn([20], dtype=torch.float32),
    stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1,
)
```
