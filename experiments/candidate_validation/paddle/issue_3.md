# PaddlePaddle #78106 | Signed infinities in float64 `erfinv`

[GitHub issue #78106](https://github.com/PaddlePaddle/Paddle/issues/78106)

The test supplies float64 values on both sides of the domain [-1, 1]. PaddlePaddle returned signed infinities where PyTorch returned NaNs.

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

# Observed output
# PyTorch erfinv output: [-1.09090893 -0.15368006  0.12506917  1.45718497         nan -0.43305197
#         nan         nan         nan -0.02634261]
# PaddlePaddle erfinv output: [-1.09090893 -0.15368006  0.12506917  1.45718497         inf -0.43305197
#        -inf         inf         inf -0.02634261]
# Maximum difference: nan
```
