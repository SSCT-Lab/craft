# PyTorch #176413 | Batched `torch.logdet` on float32 inputs

[GitHub issue #176413](https://github.com/pytorch/pytorch/issues/176413)

The script compares the two frameworks on a seeded batch of 3 by 3 matrices and reports different NaN positions. The calls use the generated `input_np` tensor.

```python
import numpy as np
import torch
import tensorflow as tf

input_data = np.array([
    [[1.3255056142807007, 1.6319661140441895, -0.31763410568237305],
     [-0.7044814825057983, -0.11586584150791168, -0.595336377620697],
     [-1.935481071472168, -0.11229047179222107, 0.2102297693490982]],
    [[-0.3306174874305725, 0.0, 0.0],
     [0.0, 0.0, 0.0],
     [0.0, 0.0, 0.0]]
], dtype=np.float32)
np.random.seed(42)
input_np = np.random.randn(2, 3, 3).astype(np.float32)

input_pt = torch.tensor(input_np)
out_pt = torch.logdet(input_pt)

input_tf = tf.constant(input_np)
out_tf = tf.linalg.logdet(input_tf)

pt_np_out = out_pt.numpy()
tf_np_out = out_tf.numpy()
max_diff = np.max(np.abs(pt_np_out - tf_np_out))
print(f"PyTorch logdet output: {pt_np_out}")
print(f"TensorFlow logdet output: {tf_np_out}")
print(f"Maximum difference: {max_diff}")
```
