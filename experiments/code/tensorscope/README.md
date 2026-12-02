# TensorScope fixed-input reproduction

This reconstruction uses converter-derived counterpart graphs, joint constraints over the frozen inputs, and target framework execution. It covers TensorFlow → PyTorch and PyTorch → TensorFlow. The forward implementation also includes the separately evaluated sampling, repair, and range-extension components. See the [reconstruction notes](tensorflow2pytorch/docs/TENSORSCOPE_RECONSTRUCTION.md) and [upstream TensorScope project](https://github.com/tensorscopepro/Tensorscope).

Start in the assembled workspace. Install the CPU framework and converter packages from the forward or reverse requirements file for the direction you will run. The reverse workflow additionally needs the shared runner's `pymongo` and `openai` packages. The two directions can use different environments.

## TensorFlow → PyTorch

```sh
python -m pip install -r experiments/craft_vs_tensorscope/tensorflow2pytorch/configs/requirements.forward.txt
python -B -m experiments.craft_vs_tensorscope.tensorflow2pytorch.tools.run_frozen --output tensorscope-tf2pt --case-id tfpt-6ecac9ff91b98846
```

Omit `--case-id` to run all 805 eligible frozen cases. Use the same output folder to resume pending cases with the same implementation and runtime. The runner checks the published fixture hashes and saves source contracts, conversion artifacts, execution results, and review evidence. `S` is based on target execution. Independent reviewers fill copies of `reviews_template.csv` and supply each via `--review-csv`. For disagreements, pass a JSON list of third-party decisions with `--adjudications`, using the review schema in `code/intent.py`. Rerun the same command with those options to calculate `P` from the saved cases. Run `python -m unittest discover -s experiments/craft_vs_tensorscope/tensorflow2pytorch/tests` for component checks.

The original `tools/full_tensorscope.py` and intent-review scripts are included for historical checkpoint replay. The [historical execution](tensorflow2pytorch/docs/FULL_RUN.md) and [review protocol](tensorflow2pytorch/docs/FULL_INTENT_REVIEW.md) describe their required pilot and review artifacts. The public-fixture entry above starts a fresh run without those historical checkpoints.

## PyTorch → TensorFlow

Install the reverse environment with `python -m pip install -r experiments/craft_vs_tensorscope/pytorch2tensorflow/configs/requirements.full.txt`. Set `--tensorscope-python` when preparing the workspace if the converter uses a separate Python installation. Run the common campaign from the Python environment for source preparation and target execution.

```sh
python -B -m experiments.pytorch2tensorflow_comparison.code.run_experiment prepare --run-name tensorscope-fresh
python -B -m experiments.pytorch2tensorflow_comparison.code.run_experiment run --run-name tensorscope-fresh --methods tensorscope --max-batches 1
python -B -m experiments.pytorch2tensorflow_comparison.code.run_experiment summarize --run-name tensorscope-fresh --methods tensorscope
```

Remove `--max-batches 1` to complete the migration. The [reverse adapter guide](pytorch2tensorflow/README.md) describes ONNX-to-TensorFlow conversion and frozen weight binding. The common runner exports the review evidence used to calculate `P`.
