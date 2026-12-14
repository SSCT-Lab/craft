# Exclusion example | PaddlePaddle t with a rank-three tensor

The archived call passes a tensor of shape `[1, 4, 1]` to `paddle.t`, whose recorded diagnostic requires rank at most two. The two singleton dimensions still count toward the rank.

```python
import paddle

paddle.set_device("cpu")
x = paddle.to_tensor([
    0.27928420901298523, 0.1900143027305603,
    -1.0171048641204834, -1.0313514471054077,
], dtype="float32").reshape([1, 4, 1])
try:
    print(paddle.t(x))
except Exception as error:
    print(type(error).__name__, str(error))
```
