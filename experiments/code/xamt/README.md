# XAMT 2025 fixed-source migration

The adapters implement XAMT 2025's three-stage API matching and parameter alignment for the fixed TensorFlow and PyTorch cases. PyTorch is the reference in both directions. TensorFlow → PyTorch inverts the lookup from the matched pairs. The code also includes the variance-guided input generation and differential oracles, which can be used independently of the fixed-source metrics.

The adaptation follows the [ISSRE 2025 paper](https://arxiv.org/html/2508.12546v1) and references the authors' [v1.0.0 source](https://github.com/beanduan22/Xamt/tree/273327b8667519f5af4b2340a43320b52e634476) and [CC BY 4.0 archive](https://zenodo.org/records/16910387). The archive checksum is `74721ad49377c195d19383c409199d795348dbc96237e7a527cb1938eda1f4e8`. The matcher, bindings and fuzzing implementation in `src/` can run independently of that archive.

## Environment and inputs

Run all commands below from the repository root. The original CPU execution environment used Python 3.10, TensorFlow 2.20.0, PyTorch 2.7.1+cpu and NumPy 1.26.4. The CPU encoding environment used Python 3.10, PyTorch 2.4.1+cpu, NumPy 1.26.4 and Transformers 4.44.2. Install the CPU PyTorch wheels from the PyTorch wheel index. Activate the appropriate environment for each step.

The tools use the [published frozen source indexes and fixtures](../../data/README.md). To use a copy of the published `experiments/data/` tree, pass `--data-root` with its location. Download the pinned MiniLM checkpoint to a user-controlled directory. All nine checkpoint files are checked against `config/sbert_checkpoint.json`.

```sh
python -m experiments.code.xamt.tools.download_model --output-dir runs/xamt/model
```

## TensorFlow → PyTorch

With the execution environment, collect public callable documentation for matching. With the encoding environment, build the three-stage matching table. The matcher uses the published 0.5 normalized edit-similarity threshold, 0.3 top-two relative margin, at most three candidate APIs, and a required parameter-structure score of two.

```sh
python -m experiments.code.xamt.tools.prepare_matching collect --direction tf2pt --output runs/xamt/forward-docs.json
python -m experiments.code.xamt.tools.prepare_matching build --direction tf2pt --documentation runs/xamt/forward-docs.json --model-dir runs/xamt/model --output-dir runs/xamt/forward-matching
```

Execute the frozen source cohort with the execution environment. The full run covers 805 eligible cases. Give `--case-id` for a smaller diagnostic cohort or `--limit` to checkpoint after a specified number of newly completed cases. Continue using the same output directory and arguments to reuse committed tasks.

```sh
python -m experiments.code.xamt.tools.run run --direction tf2pt --mapping runs/xamt/forward-matching/xamt_matching.json --output-dir runs/xamt/forward
```

## PyTorch → TensorFlow

Collect documentation in the execution environment, including runtime signatures for any additional PyTorch source APIs. Build the matching table in the encoding environment using the same scoring rules. Run the resulting mapping on the 700 eligible FreeFuzz cases in the published source indexes and fixtures.

```sh
python -m experiments.code.xamt.tools.prepare_matching collect --direction pt2tf --output runs/xamt/reverse-docs.json
python -m experiments.code.xamt.tools.prepare_matching build --direction pt2tf --documentation runs/xamt/reverse-docs.json --model-dir runs/xamt/model --output-dir runs/xamt/reverse-matching
python -m experiments.code.xamt.tools.run run --direction pt2tf --mapping runs/xamt/reverse-matching/xamt_matching.json --output-dir runs/xamt/reverse
```

## Results and intent review

Each run writes `summary.json`, `audits.json`, `reviews_template.csv`, and checkpointed per-case execution evidence to its output directory. `N` is the frozen eligible cohort, `S` counts targets that execute in their native framework, and `P` counts those that also preserve core test intent. Candidates without an available match or supported binding stay in `N`. Numeric agreement is recorded separately where source outputs are available. Variance-guided generated inputs are outside the fixed-source cohort.

To calculate `P`, record two independent rows per executable case using `reviews_template.csv`, then save the completed rows as `reviews.csv` in the output directory. The checklist covers core operation, tensor data and structure, parameters, boundary conditions, encoded properties, and actual execution without bypass. Resolve a disagreement with a third independent review in `adjudications.json` using the review schema in [`shared/intent.py`](../shared/intent.py). Historic labels from the study remain in the [published results](../../README.md). New labels reflect the independent reviews submitted for the new run.

```sh
python -m experiments.code.xamt.tools.run summarize --output-dir runs/xamt/forward
python -m experiments.code.xamt.tools.run status --output-dir runs/xamt/forward
python -m unittest discover -s experiments/code/xamt/tests
```
