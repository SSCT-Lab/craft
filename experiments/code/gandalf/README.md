# Gandalf baseline reproduction

This package runs the pinned Gandalf TensorFlow and PyTorch interpreters in the two fixed-input migration directions. It also runs the 45-task component comparison with CRAFT. The experiments exercise the relevant native operator components and their constructed targets on frozen inputs. The upstream repository is [Gandalf](https://github.com/Gandalf401/Gandalf/tree/24fe2e175e9c7a5692718a8a1431bfc4a6cacffc).

## Environment and inputs

The reported runs used Python 3.10, TensorFlow 2.20.0, Keras 3.10.0, PyTorch 2.7.1 CPU, and NumPy 1.26.4. From the hydrated CRAFT repository root, install the experiment requirements and then retrieve Gandalf. The bootstrap uses the source lock to verify every file and reproduces the checked compatibility changes. `--local-source` accepts a local copy of the pinned upstream sources for offline setup. The package contains the experiment code and the working-file hash manifest. The upstream source is retrieved separately because the pinned tree has no identifiable redistribution license.

```console
python -m pip install -r experiments/craft_vs_gandalf/requirements.txt
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -B -X utf8 experiments/craft_vs_gandalf/tensorflow2pytorch/tools/fetch_upstream.py
```

The forward runner reads `experiments/data/tensorflow/{source_cases.jsonl,tf_test_cases.json,fixtures-01.zip}`. The reverse runner reads `experiments/data/pytorch/` with its source case index, fixture ZIPs, canonical FreeFuzz export, and export verification. In both directions, `experiments/results/<direction>/case_results.csv` supplies the `craft_merged` rows for pairing by original case ID. These published datasets and CRAFT results can be hydrated using the repository's reproduction setup. The reverse runner verifies the published archive and all 988 candidate identities. If a run supplies both a freshly exported MongoDB snapshot and its receipt, it also uses the original MongoDB verification path, which requires the original source preflight index.

## Fixed-input migration

For each direction, run the migration, prepare review packets, then run the intent audit and verify the result. Repeat the commands with `pytorch2tensorflow` in place of `tensorflow2pytorch` for the reverse direction. Reuse the same run name to resume a compatible run. Add `--max-batches 1` to the first command for a migration smoke run. Use `--phase prepare` to verify the cohort before starting execution. The `review` phase reads `DASHSCOPE_API_KEY` from the environment and uses the original Qwen Plus snapshot for two independent review contexts and a third on disagreements.

```console
python -B -X utf8 -m experiments.craft_vs_gandalf.tensorflow2pytorch.code.run_experiment --run-name gandalf_reproduction
python -B -X utf8 -m experiments.craft_vs_gandalf.tensorflow2pytorch.code.intent_review --run-name gandalf_reproduction --phase prepare
python -B -X utf8 -m experiments.craft_vs_gandalf.tensorflow2pytorch.code.intent_review --run-name gandalf_reproduction --phase review
python -B -X utf8 -m experiments.craft_vs_gandalf.tensorflow2pytorch.tools.verify_frozen_input_migration --run-name gandalf_reproduction
```

The direction's `results/gandalf_reproduction/` contains the final case CSV, the CRAFT paired CSV, a summary, and per-case execution and review evidence. `S` counts native target execution with the original frozen input. `P` counts executable migrations whose review preserved the core test intent. The TF source intent fields are regenerated from the structured seeds and the frozen tensor fixtures when the original contracts are absent.

## Fixed-suite component comparison

The fresh-run launcher verifies and hydrates the exact 45-task published suite from `experiments/data/gandalf/`. Use `--phase prepare --dataset-dir PATH` if the published bundle is kept elsewhere. The performance phase runs ten repetitions for Gandalf and CRAFT, preserves the original per-case repair limit, and uses the amended cap for a fresh campaign. CRAFT model repair reads `DASHSCOPE_API_KEY` from the environment. Coverage replays the recorded attempts without making model requests and checks the pinned hashes of the scoped TensorFlow, Keras and PyTorch source files in the local installation.

```console
python -B -X utf8 experiments/craft_vs_gandalf/tensorflow2pytorch/tools/reproduce_fixed_suite.py --phase prepare
python -B -X utf8 experiments/craft_vs_gandalf/tensorflow2pytorch/tools/reproduce_fixed_suite.py --phase performance
python -B -X utf8 experiments/craft_vs_gandalf/tensorflow2pytorch/tools/reproduce_fixed_suite.py --phase coverage
python -B -X utf8 experiments/craft_vs_gandalf/tensorflow2pytorch/tools/reproduce_fixed_suite.py --phase summarize
```

The `tensorflow2pytorch/results/fixed_suite_reproduction/` directory holds the run protocol, performance records, coverage data and `reproduction_summary.json`. The fresh run uses new model responses and process timings. The historical accounting and M6 scripts document the recorded campaign. Verbatim replay of those reports requires the original code and full historical checkpoints. See the [measurement contract](tensorflow2pytorch/docs/FIXED_SUITE_MEASUREMENT_CONTRACT.md) and [interpretation limits](tensorflow2pytorch/docs/M5_V2_INTERPRETATION_LIMITS.md).
