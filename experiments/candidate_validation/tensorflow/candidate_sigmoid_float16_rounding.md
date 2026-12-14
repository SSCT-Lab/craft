# Exclusion example | TensorFlow and PyTorch sigmoid at float16 precision

The recorded maximum difference of `0.00048828` matches the spacing between adjacent float16 values in `[0.5, 1)` to the reported precision, making rounding a plausible explanation. The archive omits the original input values, so this diagnostic uses a fixed replacement tensor of the recorded shape and checks both outputs against a float64 reference.

```python
import numpy as np
import tensorflow as tf
import torch

x = np.random.RandomState(42).randn(2, 3, 4, 5).astype(np.float16)
reference = 1.0 / (1.0 + np.exp(-x.astype(np.float64)))
with tf.device("/CPU:0"):
    a = tf.math.sigmoid(tf.constant(x)).numpy().astype(np.float64)
b = torch.sigmoid(torch.from_numpy(x)).numpy().astype(np.float64)

print("Archived maximum difference", 0.00048828)
print("Float16 spacing at 0.75", float(np.spacing(np.float16(0.75))))
print("Reconstructed maximum difference", np.max(np.abs(a - b)))
for name, output in (("TensorFlow", a), ("PyTorch", b)):
    error = np.abs(output - reference)
    spacing = np.spacing(reference.astype(np.float16)).astype(np.float64)
    print(name, "maximum absolute error", error.max())
    print(name, "within one local float16 spacing", np.all(error <= spacing))
```
