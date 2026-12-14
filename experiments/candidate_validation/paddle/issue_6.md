# PaddlePaddle #76822 | Process crash during CPU softmax

[GitHub issue #76822](https://github.com/PaddlePaddle/Paddle/issues/76822)

The report describes a segmentation fault on WSL2 when softmax runs along axis -3 of a float32 tensor shaped `[3, 2, 2]`. The first snippet isolates the PaddlePaddle call for use in a separate Python process.

```python
import paddle

paddle.set_device("cpu")
x = paddle.full([3, 2, 2], 0.1, dtype="float32")
with paddle.no_grad():
    print(paddle.nn.functional.softmax(x, axis=-3).numpy())
```

<details>
<summary>Original three-file example</summary>

[Author follow-up](https://github.com/PaddlePaddle/Paddle/issues/76822#issuecomment-3641490774)

**error_test.py**

```python
# error_test.py
import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import torch
from test_fuzzing import run_test

input_tensor = torch.full((3, 2, 2), 0.1, dtype=torch.float32)

dim = -3

run_test("softmax_fuzz_case", input_tensor, dim)
```

**test_fuzzing.py**

```python
# test_fuzzing.py
import os
import torch
import tensorflow as tf
import paddle
import numpy as np
import mindspore
from mindspore import Tensor, context

from backends.paddle_softmax import PaddleSoftmax

# MindSpore environment
context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

SAVE_DIR = "fuzz_inputs"
os.makedirs(SAVE_DIR, exist_ok=True)

def save_fuzz_input(input_tensor, reason):
    """Save the input for inspection."""
    existing = [f for f in os.listdir(SAVE_DIR) if f.startswith("input_") and f.endswith(".npy")]
    idx = len(existing) + 1
    file_path = os.path.join(SAVE_DIR, f"input_{idx:04d}.npy")
    np.save(file_path, input_tensor.cpu().numpy())
    print(f"[SAVED] Problematic input saved to {file_path} (Reason: {reason})")

def compare_outputs(name, pt_out, tf_out, pd_out, ms_out, input_tensor):
    inconsistent = False

    try:
        np.testing.assert_allclose(pt_out, tf_out, rtol=1e-6, atol=1e-5)
        print(f"[SUCCESS] {name} PT vs TF matched.")
    except AssertionError as e:
        print(f"[FAILED] {name} PT vs TF differ: {str(e)}")
        inconsistent = True

    try:
        np.testing.assert_allclose(pt_out, pd_out, rtol=1e-6, atol=1e-5)
        print(f"[SUCCESS] {name} PT vs Paddle matched.")
    except AssertionError as e:
        print(f"[FAILED] {name} PT vs Paddle differ: {str(e)}")
        inconsistent = True

    try:
        np.testing.assert_allclose(pt_out, ms_out, rtol=1e-6, atol=1e-5)
        print(f"[SUCCESS] {name} PT vs MindSpore matched.")
    except AssertionError as e:
        print(f"[FAILED] {name} PT vs MindSpore differ: {str(e)}")
        inconsistent = True

    if inconsistent:
        save_fuzz_input(input_tensor, reason="Output mismatch")
        raise AssertionError("Inconsistent outputs found in fuzz_case!")


# Run the test
def run_test(name, input_tensor, dim):
    print(f"======== {name} ========")
    pd_model = PaddleSoftmax(dim)

    input_np = input_tensor.cpu().numpy()

    pt_out = 1
    tf_out = 1
    ms_out = 1

    # PaddlePaddle output
    try:
        pd_model.eval()
        paddle.set_device("cpu")
        input_pd = paddle.to_tensor(input_np)
        with paddle.no_grad():
            pd_out = pd_model(input_pd).numpy()
        print("[OK] Paddle output done.")
    except Exception as e:
        print(f"[ERROR] Paddle failed: {e}")
        save_fuzz_input(input_tensor, reason=f"Paddle error: {e}")
        return

    compare_outputs(name, pt_out, tf_out, pd_out, ms_out, input_tensor)
```

**backends/paddle_softmax.py**

```python
# paddle_softmax.py
import paddle

class PaddleSoftmax(paddle.nn.Layer):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        return paddle.nn.functional.softmax(x, axis=self.axis)
```

</details>
