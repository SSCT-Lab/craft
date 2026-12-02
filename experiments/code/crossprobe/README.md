# CrossProbe

This package adapts CrossProbe's documented API alignment, screening, usage distinction, and one-shot migration to frozen TensorFlow and PyTorch source cases. Flash supplies automatic alignment. The local BERT diagnostic fine-tunes a Siamese encoder on reviewed same-name API pairs and calibrates its cosine threshold on held-out names. The original authors' model weights are separate from this reconstruction. [CrossProbe artifact and paper](https://zenodo.org/records/15201811)

Use the commands from the repository root. The reference CPU runtime used Python 3.10, TensorFlow 2.20.0, and PyTorch 2.7.1. Install `config/requirements.txt` for the framework and API runtime. `config/requirements-bert.txt` can be installed in a separate Python environment for BERT training and matching. Commands below use `python` for the active runtime.

All documentation, matching decisions, model weights, request logs, review files, and test outputs are created under directories supplied to the commands. Source indexes and input archives are read from [`experiments/data`](../../data/README.md). To use a different data directory, pass `--data-root` to `prepare docs`, `match`, and `run`.

## Prepare public API documentation

```sh
python -m experiments.code.crossprobe.tools.prepare docs --direction tensorflow2pytorch --output runs/crossprobe/tf-docs.json
python -m experiments.code.crossprobe.tools.prepare anchors --docs runs/crossprobe/tf-docs.json --output runs/crossprobe/anchor-candidates.json
python -m experiments.code.crossprobe.tools.prepare docs --direction pytorch2tensorflow --base-docs runs/crossprobe/tf-docs.json --output runs/crossprobe/pt-docs.json
```

Review the candidate API pairs against the two public definitions and save the reviewed copy as `runs/crossprobe/anchors.json`. Set `reviewed` and `approved` to `true` for eligible same-name pairs and record the evidence in `reason`. Retain the distinctions in parameters, output structure, dtype, and applicable input domains. The reverse direction adds callable documentation for source APIs missing from the forward pool.

## Prepare matching decisions

For live Flash matching and Qwen Plus migration, supply `CRAFT_CROSSPROBE_API_KEY` for TensorFlow → PyTorch and `CRAFT_PT2TF_API_KEY` for PyTorch → TensorFlow in the environment of the launching process. `config/protocol.json` holds model and timeout settings. `--config` selects a compatible alternative for both `match` and `run`.

```sh
python -m experiments.code.crossprobe.tools.match --direction tensorflow2pytorch --variant flash --docs runs/crossprobe/tf-docs.json --anchors runs/crossprobe/anchors.json --output runs/crossprobe/tf-flash
python -m experiments.code.crossprobe.tools.match --direction pytorch2tensorflow --variant flash --docs runs/crossprobe/pt-docs.json --output runs/crossprobe/pt-flash
```

For BERT, cache the public base `bert-base-uncased` model in the training environment or pass a local directory with `--encoder`. The optional `--initial-embeddings` cache computes or reuses base-encoder vectors for negative mining. Training and BERT matching run locally.

```sh
python -m experiments.code.crossprobe.tools.train_bert --docs runs/crossprobe/tf-docs.json --anchors runs/crossprobe/anchors.json --output runs/crossprobe/bert --initial-embeddings runs/crossprobe/base-embeddings.npz
python -m experiments.code.crossprobe.tools.match --direction tensorflow2pytorch --variant bert --docs runs/crossprobe/tf-docs.json --anchors runs/crossprobe/anchors.json --model-dir runs/crossprobe/bert --output runs/crossprobe/tf-bert
python -m experiments.code.crossprobe.tools.match --direction pytorch2tensorflow --variant bert --docs runs/crossprobe/pt-docs.json --training-docs runs/crossprobe/tf-docs.json --anchors runs/crossprobe/anchors.json --model-dir runs/crossprobe/bert --output runs/crossprobe/pt-bert
```

Each matching directory contains `mapping.json`. Flash stores validated per-API decisions and request records. BERT records the calibrated threshold and verifies the training inputs, encoder files, and embeddings against the manifest.

## Migrate and review

Use the matching file and documentation for the same direction. The examples start both Flash migrations. To run BERT, substitute the corresponding BERT mapping and a new output directory. `--max-cases` limits how many unfinished cases the invocation processes. Repeat the command against the same directory to continue.

```sh
python -m experiments.code.crossprobe.tools.run run --direction tensorflow2pytorch --docs runs/crossprobe/tf-docs.json --mapping runs/crossprobe/tf-flash/mapping.json --output runs/crossprobe/tf-flash-run --max-cases 10
python -m experiments.code.crossprobe.tools.run run --direction pytorch2tensorflow --docs runs/crossprobe/pt-docs.json --mapping runs/crossprobe/pt-flash/mapping.json --output runs/crossprobe/pt-flash-run --max-cases 10
```

Each eligible original case contributes at most one terminal outcome. Screening failures remain in the source denominator N. S counts targets that executed natively with the frozen input. P requires a successful target and an independent review that confirms preservation of core operation, tensor data and structure, parameters, boundary behavior, encoded properties, and actual execution.

Use `reviews_template.csv` and the evidence paths it contains to collect two independent reviews in `reviews.csv`. Resolve disagreements with a third review in `adjudications.json`. The shared [intent reviewer](../shared/intent.py) defines the CSV and adjudication fields. Run the matching `run` command with `summarize` in place of the first `run` argument to write `summary.json`, `case_results.json`, and the reviewed audit records. `S_over_N` becomes available after the full cohort completes, and P becomes available after reviews conclude.

```sh
python -m unittest experiments.code.crossprobe.tests.test_crossprobe
```
