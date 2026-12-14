# Exclusion example | TensorFlow argmax on an empty axis

The recorded float32 tensor has shape `[1, 0]`, so axis 1 contains no index that could identify a maximum. The CPU error is consistent with that input constraint, and the automated screen marked this case as a non-issue.

```python
import tensorflow as tf

with tf.device("/CPU:0"):
    x = tf.zeros([1, 0], dtype=tf.float32)
    try:
        print(tf.math.argmax(x, axis=1, output_type=tf.int32).numpy())
    except tf.errors.InvalidArgumentError as exc:
        print("Empty reduction axis rejected", exc)

    # Control with one valid index along the same axis.
    valid = tf.zeros([1, 1], dtype=tf.float32)
    print(tf.math.argmax(valid, axis=1, output_type=tf.int32).numpy())
```
