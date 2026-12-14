# PyTorch #176381 | `RReLU` in evaluation mode

[GitHub issue #176381](https://github.com/pytorch/pytorch/issues/176381)

With identical inputs and slope bounds, the report observed different evaluation-mode outputs from PyTorch and MindSpore.

```python
import numpy as np
import torch
import mindspore

np.random.seed(42)
input_np = np.random.randn(2, 3).astype(np.float32)

torch.manual_seed(42)
rrelu_pt = torch.nn.RReLU(lower=0.1, upper=0.3)
rrelu_pt.eval()
out_pt = rrelu_pt(torch.tensor(input_np))

mindspore.set_seed(42)
rrelu_ms = mindspore.nn.RReLU(lower=0.1, upper=0.3)
rrelu_ms.set_train(False)
out_ms = rrelu_ms(mindspore.Tensor(input_np))

max_diff = np.max(np.abs(out_pt.detach().numpy().astype(np.float64) - out_ms.asnumpy().astype(np.float64)))
print("Mode: eval")
print(f"Maximum difference: {max_diff}")
```
