# PyTorch #176412 | `torch.erfinv` on a float32 column

[GitHub issue #176412](https://github.com/pytorch/pytorch/issues/176412)

For out-of-domain negative entries in the column, PyTorch reported NaNs where PaddlePaddle reported negative infinities.

```python
import numpy as np
import torch
import paddle

input_data = [[0.2596988081932068], [-0.9840201735496521], [-0.2839934229850769],
              [0.931747317314148], [-1.0186134576797485], [-1.6229819059371948],
              [-0.2458077371120453], [-1.4968321323394775], [-0.9785251617431641],
              [0.8734411001205444]]
input_np = np.array(input_data, dtype=np.float32)

input_pt = torch.tensor(input_np)
out_pt = torch.erfinv(input_pt)

input_pd = paddle.to_tensor(input_np)
out_pd = paddle.erfinv(input_pd)

pt_np = out_pt.numpy().astype(np.float64)
pd_np = out_pd.numpy().astype(np.float64)
max_diff = np.max(np.abs(pt_np - pd_np))
print(f"PyTorch erfinv output:\n{out_pt.numpy()}")
print(f"PaddlePaddle erfinv output:\n{out_pd.numpy()}")
print(f"Maximum difference: {max_diff}")
```
