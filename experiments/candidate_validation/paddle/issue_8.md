# PaddlePaddle #78462 | Dtype error in `masked_fill`

[GitHub issue #78462](https://github.com/PaddlePaddle/Paddle/issues/78462)

Using a Python integer as the fill value for an int32 tensor triggered an int32/int64 mismatch when PaddlePaddle read the scalar.

```python
import numpy as np
import paddle

print("paddle:", paddle.__version__)

x = paddle.to_tensor(np.array([[1, 2], [3, 4]], dtype=np.int32))
mask = paddle.to_tensor(np.array([[True, False], [False, True]], dtype=np.bool_))

# Failing call
out = paddle.masked_fill(x, mask, 0)
print(out)
```
