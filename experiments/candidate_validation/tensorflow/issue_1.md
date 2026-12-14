# TensorFlow #111381 | Different `logdet` results on 3 by 3 matrices

[GitHub issue #111381](https://github.com/tensorflow/tensorflow/issues/111381)

The reported TensorFlow and PyTorch outputs differed in their NaN positions for a batch of two float32 matrices.

```python
import numpy as np
import torch
import tensorflow as tf

np.random.seed(42)
input_np = np.random.randn(2, 3, 3).astype(np.float32)

input_pt = torch.tensor(input_np)
out_pt = torch.logdet(input_pt)

input_tf = tf.constant(input_np)
out_tf = tf.linalg.logdet(input_tf)

pt_np_out = out_pt.numpy()
tf_np_out = out_tf.numpy()
max_diff = np.max(np.abs(pt_np_out - tf_np_out))
print(f"PyTorch logdet: {pt_np_out}")
print(f"TensorFlow logdet: {tf_np_out}")
print(f"Maximum difference: {max_diff}")
# output:
# PyTorch logdet output: [0.08860854        nan]
# TensorFlow logdet output: [nan nan]
# Maximum difference: nan
```
