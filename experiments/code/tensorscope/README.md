# TensorScope fixed-input reproduction

The reproduction uses converter-derived counterparts and Z3 constraints on the published frozen inputs. The TensorFlow → PyTorch path uses `tf2onnx` and `onnx2torch`. The PyTorch → TensorFlow path uses `torch.onnx.export` and `onnx2tf`. Sampling, error refinement, and range extension are in `src/forward.py`. [Upstream TensorScope](https://github.com/tensorscopepro/Tensorscope)

Run these commands from the repository root with Python 3.10. Use a separate environment for each direction if needed.

```sh
python -m pip install -r experiments/code/tensorscope/config/requirements-forward.txt
python -B -m experiments.code.tensorscope.tools.run tensorflow2pytorch --output runs/tensorscope-tf2pt --case-id tfpt-6ecac9ff91b98846
```

```sh
python -m pip install -r experiments/code/tensorscope/config/requirements-reverse.txt
python -B -m experiments.code.tensorscope.tools.run pytorch2tensorflow --output runs/tensorscope-pt2tf --case-id pttf-59c51f37e33b8f50
```

Omit `--case-id` for all eligible cases. `--data` accepts an alternative directory with the published `tensorflow/` and `pytorch/` layout. Reuse the output directory with the same configuration to resume. The two directions produce the same per-case evidence and summary format. Fill copies of `reviews_template.csv` and pass them with `--review-csv` to `python -m experiments.code.shared.review --audits RUN/audits.json --output RUN/intent_summary.json` to compute P after independent review. The numerical comparison is recorded separately.

```sh
python -B -m unittest discover -s experiments/code/tensorscope/tests
```
