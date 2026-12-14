# Exclusion example | PaddlePaddle Bernoulli sampling with probabilities outside [0, 1]

The recorded input includes negative probabilities and a value above one. Bernoulli sampling requires every probability to lie in [0, 1], which explains the reported range error.

```python
import paddle

paddle.set_device("cpu")
probabilities = paddle.to_tensor([
    [0.44381943345069885, 0.774634063243866, -0.9269304871559143],
    [-0.05952535569667816, -3.241267442703247, -1.0243875980377197],
    [-0.25256815552711487, -1.2477831840515137, 1.6324113607406616],
], dtype="float32")
try:
    print(paddle.bernoulli(probabilities))
except Exception as error:
    print(type(error).__name__, str(error))
```
