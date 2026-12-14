# PaddlePaddle #78466 | Missing float16 CPU kernel for `abs`

[GitHub issue #78466](https://github.com/PaddlePaddle/Paddle/issues/78466)

The reported CPU build rejected `paddle.abs` on a 4 by 4 float16 tensor because the float16 kernel was unavailable.

```python
# Reproduction example
import numpy as np
import paddle

print("paddle:", paddle.__version__)

x = paddle.to_tensor(np.ones((4, 4), dtype=np.float16))
print(paddle.abs(x))
```
