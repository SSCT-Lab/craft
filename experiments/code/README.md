# Baseline reproduction code

The four implementations below reproduce the baseline mechanisms adapted for CRAFT's fixed-source TensorFlow and PyTorch migration experiments.

| Baseline | Source and run instructions |
| --- | --- |
| CrossProbe | [Flash and local BERT matching, screening, and migration](crossprobe/README.md) |
| TensorScope | [Converter-derived counterparts, joint constraints, and native execution](tensorscope/README.md) |
| XAMT 2025 | [API matching, argument binding, and variance-guided generation](xamt/README.md) |
| Gandalf | [Both migration directions and the 45-task component experiment](gandalf/README.md) |

The adapters, original batch and review runners, protocol configurations and tests are in the per-method folders. `shared/` contains common source preparation, evidence handling and the PyTorch → TensorFlow campaign driver. Protocols and dependencies are described in each method's guide. The recorded runs used CPU, Python 3.10, TensorFlow 2.20.0, and PyTorch 2.7.1.

## Prepare the workspace

From a complete repository checkout, run the following with Python 3.10 or later. Choose a new short path outside `experiments/`. The script copies the published source fixtures and recreates the module layout expected by the original entry points.

```sh
python experiments/code/prepare_workspace.py --output baseline-workspace
cd baseline-workspace
```

Pass `--matching-python` or `--tensorscope-python` with an absolute path to use separate installed environments. Both default to the interpreter that runs the preparation script. Read the method guide before installing its dependencies or running a campaign. In the assembled workspace the guides are at `experiments/craft_vs_<method>/README.md`.

The [source datasets](../data/README.md) and [published results](../README.md) provide the shared frozen cohorts and historical outcome tables. For a new experiment, use the fresh-run instructions in each method's guide. Historical resume commands require the original checkpoints and review evidence. Live model-based migration and intent review use the model and credential environment variables documented in the respective guides. New responses and local model retraining may change the outcomes.
