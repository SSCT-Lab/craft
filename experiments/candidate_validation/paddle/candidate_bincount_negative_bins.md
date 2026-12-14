# Exclusion example | PaddlePaddle bincount with negative bin indices

Four of the five recorded integers are negative. Since each input value indexes a nonnegative bin, the recorded rejection is consistent with the input constraint.

```python
import paddle

paddle.set_device("cpu")
bins = paddle.to_tensor([-1, -10, -3, 1, -6], dtype="int64")
try:
    print(paddle.bincount(bins))
except Exception as error:
    print(type(error).__name__, str(error))
```
