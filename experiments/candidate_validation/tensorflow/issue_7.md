# TensorFlow #111380 | Diagonal offset and output shape

[GitHub issue #111380](https://github.com/tensorflow/tensorflow/issues/111380)

The posted comparison returns a 5 by 5 matrix from `torch.diagflat` and a 4 by 4 matrix from `tf.linalg.diag`. It sets `offset=1` only on the PyTorch side, so the calls use different diagonals.

```python
import numpy as np
import torch
import tensorflow as tf

input_data = [0.23347382247447968, -0.032445747405290604, -0.03567954897880554, 1.7368338108062744]
input_np = np.array(input_data, dtype=np.float32)
offset = 1

input_pt = torch.tensor(input_np)
out_pt = torch.diagflat(input_pt, offset=offset)

input_tf = tf.constant(input_np)
out_tf = tf.linalg.diag(input_tf)

pt_np_out = out_pt.numpy()
tf_np_out = out_tf.numpy()
print(f"PyTorch output shape: {pt_np_out.shape}")   # (5, 5)
print(f"TensorFlow output shape: {tf_np_out.shape}") # (4, 4)
if pt_np_out.shape != tf_np_out.shape:
    print(f"Shape mismatch: PyTorch {pt_np_out.shape} vs TensorFlow {tf_np_out.shape}")
else:
    max_diff = np.max(np.abs(pt_np_out - tf_np_out))
    print(f"Maximum difference: {max_diff}")

# output:
# PyTorch output shape: (5, 5)
# TensorFlow output shape: (4, 4)
# Shape mismatch: PyTorch (5, 5) vs TensorFlow (4, 4)
```
