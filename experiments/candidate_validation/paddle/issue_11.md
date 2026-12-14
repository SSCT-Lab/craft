# PaddlePaddle #78468 | Mixed dtypes in `greater_equal`

[GitHub issue #78468](https://github.com/PaddlePaddle/Paddle/issues/78468)

Comparing an int32 tensor with a float32 tensor raised a type promotion error in the reported PaddlePaddle version.

```python
# Reproduction example
import numpy as np
import paddle

x = paddle.to_tensor(np.array([1, 2, 3], dtype=np.int32))
y = paddle.to_tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32))

print(paddle.greater_equal(x, y))
```
