# TensorFlow #121912 | Missing float16 kernel in `tf.linalg.expm`

[GitHub issue #121912](https://github.com/tensorflow/tensorflow/issues/121912)

The reported float16 matrix exponential failed inside `MatrixSolve` when TensorFlow could not select a half-precision kernel. The script attempts the GPU first and stops at the first unhandled exception.

```python
import tensorflow as tf

print("tensorflow:", tf.__version__)

for device in ["/GPU:0", "/CPU:0"]:
    print("\nDevice:", device)
    with tf.device(device):
        x = tf.ones([2, 1, 1, 1], dtype=tf.float16)
        out = tf.linalg.expm(x)
    print(out.numpy(), out.shape, out.dtype, out.device)
```
