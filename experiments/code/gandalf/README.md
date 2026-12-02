# Gandalf

This reproduction uses pinned Gandalf CPU interpreters on the frozen TensorFlow → PyTorch and PyTorch → TensorFlow cohorts. A separate 45-task experiment measures paired native construction, execution, numeric agreement, coverage and processing cost.

## Setup

Run the commands from the repository root with Python 3.10. Fetch the pinned upstream sources and verify the recorded compatibility changes. `--local-source` accepts a local copy of the original pinned files. The upstream repository did not identify a redistribution license at the experiment commit. [Pinned Gandalf source](https://github.com/Gandalf401/Gandalf/tree/24fe2e175e9c7a5692718a8a1431bfc4a6cacffc)

```sh
python -m pip install -r experiments/code/gandalf/requirements.txt
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python experiments/code/gandalf/tools/fetch_upstream.py --output-dir reproduction_inputs/gandalf
```

All commands read experiments from `experiments/data/` by default. `--data-dir` can point to an external root containing the `tensorflow/`, `pytorch/`, and `gandalf/` data directories. Choose a separate output directory for each run. Source files are kept under `src/`, entry points under `tools/`, configuration and upstream locks under `config/`, and local checks under `tests/`.

## Fixed-input migration

```sh
python experiments/code/gandalf/tools/run.py migration --upstream-dir reproduction_inputs/gandalf/engine --output-dir reproduction_results/gandalf/tensorflow2pytorch --direction tensorflow2pytorch
python experiments/code/gandalf/tools/run.py migration --upstream-dir reproduction_inputs/gandalf/engine --output-dir reproduction_results/gandalf/pytorch2tensorflow --direction pytorch2tensorflow
```

The runner verifies source cohort counts and frozen inputs before execution. Use `--phase prepare` to check the cohort or `--max-batches 1` for a bounded migration. `--case-id` selects a named source case for diagnosis. The same output directory resumes work under the same input and code fingerprints.

`case_results.csv` records native execution success (`S`) for each original case, and `summary.json` records aggregate counts and status. The six-dimension intent audit uses `audits.json` and `review_template.csv`. Submit two independent reviews, with a separate adjudication if they disagree. The shared review tool computes the preservation count (`P`) from the completed reviews. See its `--help` for adjudication file options.

```sh
python -m experiments.code.shared.review --audits reproduction_results/gandalf/tensorflow2pytorch/audits.json --review-csv review-a.csv --review-csv review-b.csv --output reproduction_results/gandalf/tensorflow2pytorch/intent_result.json
```

## Fixed suite

```sh
python experiments/code/gandalf/tools/run.py fixed-suite --upstream-dir reproduction_inputs/gandalf/engine --output-dir reproduction_results/gandalf/fixed_suite --phase performance
python experiments/code/gandalf/tools/run.py fixed-suite --upstream-dir reproduction_inputs/gandalf/engine --output-dir reproduction_results/gandalf/fixed_suite --phase coverage
```

The suite verifies all 45 original tasks and evaluates both native outputs against the frozen TensorFlow reference. It defaults to ten isolated repetitions. The coverage phase replays the completed performance runs using locked TensorFlow, Keras and PyTorch source files. It verifies that instrumentation preserves native output fingerprints. Each run keeps case-level outputs, timing and resource measurements in its external result directory.
