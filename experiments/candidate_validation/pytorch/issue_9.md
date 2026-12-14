# PyTorch #176415 | NaN positions in `torch.logdet`

[GitHub issue #176415](https://github.com/pytorch/pytorch/issues/176415)

For a batch of sixteen 2 by 2 float32 matrices, PyTorch and TensorFlow returned NaNs at different positions. The script also counts nonpositive determinants.

```python
import numpy as np
import torch
import tensorflow as tf

np.random.seed(42)
input_np = np.random.randn(4, 4, 2, 2).astype(np.float32)

input_pt = torch.tensor(input_np)
out_pt = torch.logdet(input_pt)

input_tf = tf.constant(input_np)
out_tf = tf.linalg.logdet(input_tf)

pt_np_out = out_pt.numpy()
tf_np_out = out_tf.numpy()
max_diff = np.max(np.abs(pt_np_out - tf_np_out))
neg_det_count = np.sum(np.linalg.det(input_np) <= 0)
print(f"Number of matrices with non-positive determinant: {neg_det_count}")
print(f"PyTorch logdet output: {pt_np_out}")
print(f"TensorFlow logdet output: {tf_np_out}")
print(f"Maximum difference: {max_diff}")
```
