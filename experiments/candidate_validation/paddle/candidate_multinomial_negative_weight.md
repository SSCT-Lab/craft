# Exclusion example | PaddlePaddle multinomial sampling with a negative weight

The second sampling weight is negative. Sampling with replacement still requires nonnegative weights, which explains the recorded input error.

```python
import paddle

paddle.set_device("cpu")
weights = paddle.to_tensor([
    0.686172604560852, -0.10445438325405121,
    0.3949888050556183, 2.1420998573303223,
], dtype="float32")
try:
    print(paddle.multinomial(weights, num_samples=2, replacement=True))
except Exception as error:
    print(type(error).__name__, str(error))
```
