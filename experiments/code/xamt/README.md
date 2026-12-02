# XAMT 2025 fixed-source reproduction

This directory contains the independent reconstruction used to compare XAMT 2025 with CRAFT in both TensorFlow/PyTorch directions. The matcher implements name similarity, Sentence-BERT documentation similarity, and parameter-structure filtering. The two adapters bind each source case's frozen inputs to the selected target API. The matching and migration steps run locally. The separate variance-guided fuzzing components are included for inspection and testing.

The cited XAMT artifact is the [ISSRE 2025 paper](https://arxiv.org/html/2508.12546v1), [release v1.0.0](https://github.com/beanduan22/Xamt/tree/273327b8667519f5af4b2340a43320b52e634476), and [Zenodo record 16910387](https://zenodo.org/records/16910387). Zenodo lists CC BY 4.0 for the artifact. The official archive has SHA-256 `74721ad49377c195d19383c409199d795348dbc96237e7a527cb1938eda1f4e8`. The local reconstruction can run independently of that archive. [Reconstruction notes](tensorflow2pytorch/docs/XAMT_RECONSTRUCTION.md)

## Environment and matching inputs

Keep the paths below relative to the assembled CRAFT repository root. The original CPU execution environment used Python 3.10, TensorFlow 2.20.0, PyTorch 2.7.1+cpu, NumPy 1.26.4, psutil 5.9.0, and PyMongo 4.15.0. The separate matching environment used Python 3.10, PyTorch 2.4.1+cpu, NumPy 1.26.4, and Transformers 4.44.2. Install CPU PyTorch wheels from the PyTorch index for each environment.

```text
python -B experiments/craft_vs_xamt/tensorflow2pytorch/tools/download_sbert.py
```

The downloader retrieves `sentence-transformers/all-MiniLM-L6-v2` at the revision in `tensorflow2pytorch/configs/sbert_checkpoint.json` and checks each file. A verified copy of the same checkpoint can be placed at `tensorflow2pytorch/models/all-MiniLM-L6-v2/` before running the downloader for offline verification.

Collect the shared public API documentation using the execution environment. `data/` in the following commands is the public dataset tree at `experiments/data/`.

```text
python -B experiments/craft_vs_crossprobe/tensorflow2pytorch/code/alignment.py collect --tf-apis experiments/data/tensorflow/tf_test_cases.json --output experiments/craft_vs_crossprobe/tensorflow2pytorch/data/crossprobe_public_docs_v2.json
```

Copy `crossprobe_public_docs_v2.json` to `experiments/craft_vs_xamt/tensorflow2pytorch/data_public_docs.snapshot.json`. The original snapshot has SHA-256 `2d676c8d28461b857ffca4ce0982941ad9fd93408513c82c54db6f7f62b159c2`. Runtime introspection can embed process-specific addresses in callable defaults, so a regenerated snapshot may have a different byte hash.

## TensorFlow → PyTorch

With the matching interpreter, generate `data/xamt_matching.json` and its audit and embedding cache.

```text
python -B experiments/craft_vs_xamt/tensorflow2pytorch/code/prepare_matching.py
```

With the execution interpreter, use the public source fixtures and the original adapter and checkpoint engine. The publication entry point starts a fresh campaign on the 805 source-executable cases, including the 12 cases already executed in the historical pilot. It retains no-match, unsupported bindings, and execution failures in the denominator. `--case-id` can be repeated for a smaller diagnostic run. Omit `--max-batches` for all remaining work. Repeating `run` with the same arguments resumes the existing checkpoint.

```text
python -B experiments/craft_vs_xamt/tensorflow2pytorch/code/replay_public.py run --run-dir runs/xamt-tf2pt --max-batches 1
python -B experiments/craft_vs_xamt/tensorflow2pytorch/code/replay_public.py status --run-dir runs/xamt-tf2pt
```

`progress.json` contains N and S. The run emits `reviews_template.csv` with the six intent criteria. Submit two independent reviews per executable case in `reviews.csv` and use a third reviewer where they disagree. Provide such decisions in `adjudications.json` with the same fields as the validated review objects in `code/intent.py`. The `summarize` phase applies the review protocol and records P once the reviews are complete.

```text
python -B experiments/craft_vs_xamt/tensorflow2pytorch/code/replay_public.py summarize --run-dir runs/xamt-tf2pt
```

`code/run_experiment.py`, `code/run_full.py`, and the `results/full_v1_20261117/` Python scripts reproduce the historical pilot reuse, execution, and review orchestration. Resuming that campaign requires its original generated receipts, snapshots, and review artifacts. The scripts are included to document the historical protocol and the publication entry point can be used to rerun execution from the public fixtures.

## PyTorch → TensorFlow

The reverse adapter is in `pytorch2tensorflow/code/xamt_adapter.py` and runs through the shared PyTorch → TensorFlow campaign. Place the public `experiments/data/pytorch/freefuzz-torch.argVS.jsonl` at `experiments/pytorch2tensorflow_comparison/data/snapshots/freefuzz-torch.argVS.jsonl`, along with `input_lock.json` recording `snapshot_sha256` `cced78fcd1236d9a57a44a98a5337fe81cbcf9584ab260b407c6f3bfda34cf44`. Configure the matching interpreter in the shared `configs/protocol.json` setting `matching_python`. The common campaign also reads the existing CRAFT mapping at `component/data/api_mappings_final.csv` to fingerprint the experiment environment. The XAMT matcher does not use the CRAFT mapping.

```text
python -B -m experiments.pytorch2tensorflow_comparison.code.run_experiment prepare --run-name xamt-pt2tf
python -B -m experiments.pytorch2tensorflow_comparison.code.run_experiment run --run-name xamt-pt2tf --methods xamt
python -B -m experiments.pytorch2tensorflow_comparison.code.run_experiment summarize --run-name xamt-pt2tf --methods xamt
```

`prepare` applies the original three-per-API FreeFuzz sampling rule and runs source preflight. The published comparison used 700 source-executable cases. Verify the regenerated cohort against the published source index before comparing the outcomes. Review templates and results live under `pytorch2tensorflow/results/<run-name>/xamt/`. With reviewed CSV and optional adjudications in that directory, rerun `summarize` to calculate P.

The historical reverse batch runner and integrity checks are in the shared `tools/run_xamt.py` and `tools/verify_xamt.py`. Those entry points validate the original matching and cohort records, which are generated during the historical experiment. A new public run can use the shared runner shown above with newly generated checkpoints.

## Tests

```text
python -B -m unittest discover -s experiments/craft_vs_xamt/tensorflow2pytorch/tests
```
