# PyTorch #188087 | Explicit `dim=None` in `torch.nanmedian`

[GitHub issue #188087](https://github.com/pytorch/pytorch/issues/188087)

Omitting `dim` reduced the entire tensor, while an explicit `dim=None` triggered a named-dimension lookup error on the reported build.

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
    x = torch.tensor([1.0, float("nan"), 3.0], device=device)
    run(f"torch.nanmedian(x) on {device}", lambda x=x: torch.nanmedian(x))
    run(f"torch.nanmedian(x, dim=None) on {device}", lambda x=x: torch.nanmedian(x, dim=None))
```
