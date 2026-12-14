# PaddlePaddle #78461 | Missing float16 CPU kernel for `multiply`

[GitHub issue #78461](https://github.com/PaddlePaddle/Paddle/issues/78461)

The reported Windows CPU build could not dispatch elementwise multiplication on two float16 tensors because the corresponding kernel was unregistered.

```python
# Reproduction example
import numpy as np
import paddle

print("paddle:", paddle.__version__)

x = paddle.to_tensor(np.ones((2, 3), dtype=np.float16))
y = paddle.to_tensor(np.ones((2, 3), dtype=np.float16))

# Example operator: multiply
out = paddle.multiply(x, y)
print(out)
```
