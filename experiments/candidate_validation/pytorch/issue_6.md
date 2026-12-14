# PyTorch #176385 | `torch.erfinv` on a float64 vector

[GitHub issue #176385](https://github.com/pytorch/pytorch/issues/176385)

The report compares inputs below -1 and above 1. PyTorch returned NaNs where PaddlePaddle returned signed infinities.

```python
import numpy as np
import torch
import paddle

input_data = [-0.877115400943947, -0.17205383221963766, 0.14039304124475271,
              0.9606750841273599, 1.4295494246249612, -0.45974536025361523,
              -1.4130413570449318, 1.8013200780067657, 1.0087162320309664,
              -0.02971757573285859]
input_np = np.array(input_data, dtype=np.float64)

input_pt = torch.tensor(input_np)
out_pt = torch.erfinv(input_pt)

input_pd = paddle.to_tensor(input_np)
out_pd = paddle.erfinv(input_pd)

pt_np = out_pt.numpy()
pd_np = out_pd.numpy()
oob_mask = np.abs(input_np) >= 1
print(f"PyTorch erfinv output: {pt_np}")
print(f"PaddlePaddle erfinv output: {pd_np}")
max_diff = np.max(np.abs(pt_np - pd_np))
print(f"Maximum difference: {max_diff}")
```
