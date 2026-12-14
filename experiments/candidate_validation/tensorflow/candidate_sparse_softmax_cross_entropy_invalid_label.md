# Exclusion example | TensorFlow sparse softmax cross entropy with an out-of-range label

The archived CPU error reports labels `[1, 6, 3]` for five classes, whose valid indices run from 0 to 4. The automated screen attributed the rejection to label 6, and this reconstruction uses zero logits because the record preserves only their shape and dtype.

```python
import tensorflow as tf

with tf.device("/CPU:0"):
    logits = tf.zeros([3, 5], dtype=tf.float64)
    for values in ([1, 6, 3], [1, 4, 3]):
        labels = tf.constant(values, dtype=tf.int32)
        try:
            loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=labels, logits=logits
            )
            print(values, loss.numpy())
        except tf.errors.InvalidArgumentError as exc:
            print(values, "Rejected label", exc)
```
