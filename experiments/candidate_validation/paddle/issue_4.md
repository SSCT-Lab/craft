# PaddlePaddle #78107 | Negative inputs to `erfinv`

[GitHub issue #78107](https://github.com/PaddlePaddle/Paddle/issues/78107)

For entries below -1 in a two-dimensional float32 input, PaddlePaddle returned negative infinity where PyTorch returned NaN.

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
print(f"Maximum difference: {max_diff}")

# Observed maximum difference: nan
# PyTorch erfinv output:
# [[ 0.23437373]
#  [-1.7036861 ]
#  [-0.2572462 ]
#  [ 1.2892925 ]
#  [        nan]
#  [        nan]
#  [-0.2214067 ]
#  [        nan]
#  [-1.6260135 ]
#  [ 1.0803272 ]]
# PaddlePaddle erfinv output:
# [[ 0.2343738 ]
#  [-1.7036862 ]
#  [-0.2572462 ]
#  [ 1.2892925 ]
#  [       -inf]
#  [       -inf]
#  [-0.22140673]
#  [       -inf]
#  [-1.6260134 ]
#  [ 1.0803269 ]]
# Maximum difference: nan
```
