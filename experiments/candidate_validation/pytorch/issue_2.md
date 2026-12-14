# PyTorch #188088 | Mixed bounds in `torch.clamp`

[GitHub issue #188088](https://github.com/pytorch/pytorch/issues/188088)

The reported version rejected bounds combining one tensor and one number. The script also checks two tensor bounds and two numeric bounds as controls.

```python
import torch
import traceback

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda:", torch.version.cuda)
    print("gpu:", torch.cuda.get_device_name(0))


def run(label, fn):
    print(f"\n=== {label} ===")
    try:
        out = fn()
        print("ok:", out, out.shape, out.dtype, out.device)
    except Exception:
        traceback.print_exc()


devices = ["cpu"]
if torch.cuda.is_available():
    devices.append("cuda")

for device in devices:
    x = torch.tensor([-2.0, 0.5, 3.0], device=device)
    tensor_min = torch.tensor([-1.0, 0.0, 1.0], device=device)
    tensor_max = torch.tensor([1.0, 1.0, 2.0], device=device)

    run(
        f"tensor min + number max on {device}",
        lambda x=x, tensor_min=tensor_min: torch.clamp(x, min=tensor_min, max=1.0),
    )
    run(
        f"number min + tensor max on {device}",
        lambda x=x, tensor_max=tensor_max: torch.clamp(x, min=-1.0, max=tensor_max),
    )
    run(
        f"tensor min + tensor max on {device}",
        lambda x=x, tensor_min=tensor_min, tensor_max=tensor_max: torch.clamp(x, min=tensor_min, max=tensor_max),
    )
    run(
        f"number min + number max on {device}",
        lambda x=x: torch.clamp(x, min=-1.0, max=1.0),
    )
```
