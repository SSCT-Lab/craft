# TensorFlow #111468 | NaN from `tf.linalg.logdet`

[GitHub issue #111468](https://github.com/tensorflow/tensorflow/issues/111468)

A nonsymmetric float64 matrix with a positive determinant produced NaN in TensorFlow and a finite value in PyTorch. A positive determinant alone does not establish positive definiteness.

```python
import numpy as np
import torch
import tensorflow as tf

input_data = [
    [-0.44332579318682674, -0.14522185536296073, 0.14717903848811734],
    [0.08460438987005668, -0.6951234296799749, 0.24125915763781158],
    [0.34045975782091975, 0.6165841633753035, 0.5205773942639326]
]
input_np = np.array(input_data, dtype=np.float64)

input_pt = torch.tensor(input_np)
out_pt = torch.logdet(input_pt)

input_tf = tf.constant(input_np)
out_tf = tf.linalg.logdet(input_tf)

pt_val = out_pt.numpy()
tf_val = out_tf.numpy()
det_val = np.linalg.det(input_np)
print(f"Matrix determinant: {det_val}")
print(f"PyTorch logdet output: {pt_val}")
print(f"TensorFlow logdet output: {tf_val}")
print(f"Difference: {np.abs(pt_val - tf_val)}")
# output:
# Matrix determinant: 0.2633489202527668
# PyTorch logdet output: -1.3342754331075959
# TensorFlow logdet output: nan
# Difference: nan
```
