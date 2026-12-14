# PaddlePaddle #78463 | Access to `shape[10]`

[GitHub issue #78463](https://github.com/PaddlePaddle/Paddle/issues/78463)

The posted snippet accesses index 10 of the shape of an 11-dimensional tensor. PaddlePaddle reported that dimension access was implemented only for indices 0 through 9.

```python
# Reproduction example
import paddle

x = paddle.ones([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype='float32')
print(x.shape[10])
```
