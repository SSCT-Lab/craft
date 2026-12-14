# PaddlePaddle #78469 | Rank limit in `logsumexp`

[GitHub issue #78469](https://github.com/PaddlePaddle/Paddle/issues/78469)

Reducing the last axis of a rank-five input raised an error that limited `logsumexp` to tensors of rank four or less.

```python
# Reproduction example
import paddle

x = paddle.ones([1, 1, 1, 1, 1], dtype='float32')
print(paddle.logsumexp(x, axis=-1))
```
