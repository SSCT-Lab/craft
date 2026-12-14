# PaddlePaddle #78087 | Out-of-domain float32 value in `erfinv`

[GitHub issue #78087](https://github.com/PaddlePaddle/Paddle/issues/78087)

For the fourth input value, approximately -1.46543, the report shows negative infinity from PaddlePaddle and NaN from PyTorch.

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
# Observed output
# Input values: [ 0.7778396  -0.9116541   0.43586117 -1.4654309  -0.73877895]
# Out-of-domain indices: [3]
# PyTorch erfinv output: [ 0.8632385  -1.2050432   0.40779194         nan -0.7944414 ]
# PaddlePaddle erfinv output: [ 0.8632385  -1.2050431   0.40779188        -inf -0.79444134]
# Maximum difference: nan
```
