# TensorFlow #111379 | Small differences in batched matrix multiplication

[GitHub issue #111379](https://github.com/tensorflow/tensorflow/issues/111379)

The report compared `tf.linalg.matmul` with `torch.bmm` on the same float32 tensors and observed a maximum absolute difference of approximately `9.54e-7`.

```python
import numpy as np
import torch
import tensorflow as tf

np.random.seed(42)
input_np = np.random.randn(8, 131072, 3).astype(np.float32)
mat2_np = np.random.randn(8, 3, 3).astype(np.float32)

input_pt = torch.tensor(input_np)
mat2_pt = torch.tensor(mat2_np)
out_pt = torch.bmm(input_pt, mat2_pt)

input_tf = tf.constant(input_np)
mat2_tf = tf.constant(mat2_np)
out_tf = tf.linalg.matmul(input_tf, mat2_tf)

pt_np_out = out_pt.numpy()
tf_np_out = out_tf.numpy()
max_diff = np.max(np.abs(pt_np_out - tf_np_out))
print(f"PyTorch output shape: {pt_np_out.shape}")
print(f"TensorFlow output shape: {tf_np_out.shape}")
print(f"Maximum difference: {max_diff}")

# raw output:
# Maximum difference: 9.5367431640625e-07
```
