# PyTorch #176384 | Out-of-domain input to `torch.erfinv`

[GitHub issue #176384](https://github.com/pytorch/pytorch/issues/176384)

For a float32 vector with one entry below -1, the report shows NaN in PyTorch and negative infinity in PaddlePaddle.

```python
import numpy as np
import torch
import paddle

input_data = [0.7778396010398865, -0.9116541147232056, 0.43586117029190063,
              -1.4654308557510376, -0.7387789487838745]
input_np = np.array(input_data, dtype=np.float32)

input_pt = torch.tensor(input_np)
out_pt = torch.erfinv(input_pt)

input_pd = paddle.to_tensor(input_np)
out_pd = paddle.erfinv(input_pd)

pt_np = out_pt.numpy().astype(np.float64)
pd_np = out_pd.numpy().astype(np.float64)
max_diff = np.max(np.abs(pt_np - pd_np))
print(f"PyTorch erfinv output: {out_pt.numpy()}")
print(f"PaddlePaddle erfinv output: {out_pd.numpy()}")
print(f"Maximum difference: {max_diff}")
```
