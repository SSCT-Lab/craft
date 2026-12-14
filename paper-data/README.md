# CRAFT — data for the current TSE manuscript

This directory contains the experiment data selected for manuscript commit
`466846b521ee68640fbee3c6acfefa6950985e74` (2026-12-10).
The source repository snapshot is
`7f5c2d46a70d9ff96d1ce4cb2f49e18bd935662f`.

| Paper table | Data | Supporting records |
| --- | --- | --- |
| I — candidate validation | [CSV](tables/01_candidate_validation.csv) | [Case documents](../experiments/candidate_validation/) and [calculation](calculations/candidate_validation.py) |
| II — bug summary | [CSV](tables/02_bug_summary.csv) | 30 manuscript classifications and maintainer statuses |
| III — traditional converters | [CSV](tables/03_traditional_conversion.csv) | [TensorFlow records](conversion/) and [PyTorch batches](calculations/execution.py) |
| IV — fixed-source migration | [CSV](tables/04_fixed_source_migration.csv) | [12,040 method/case records](migration/index.json), [1,505 frozen source cases](sources/) |
| V — generation cost | [CSV](tables/05_generation_cost.csv) | [Request usage](cost/request_usage.csv) and [stage selections](cost/selected_usage.json) |
| VI — repair and fuzzing | [CSV](tables/06_repair_fuzzing.csv) | [Matching execution summaries and available details](repair/index.json) |
| VII — no-repair ablation | [CSV](tables/07_no_repair_ablation.csv) | Derived from the same attempts as Table VI |

## Included results

- Table IV retains exactly eight methods in each direction. CRAFT uses the
  completed campaign. DLLens and MirrorFuzz use the **first candidate**, as
  checked by the authors. CrossProbe-Flash and CrossProbe-BERT remain separate.
- `E` is target executability, corresponding to `S` in the archived records.
  `P` is the resolved intent-preservation label; it is not inferred from
  numerical agreement. Latest applicable human adjudications are included in
  the exported labels. Available selected-target review records are under
  each direction's `reviews/` directory.
- The 700 PT→TF and 805 TF→PT cohorts retain their original case IDs and frozen
  fixture archives. Each case is counted once per method. The target archives
  contain the 1,650 executable DLLens/MirrorFuzz first-candidate programs and
  their available execution evidence; no feedback targets are included.
- Tables VI and VII satisfy `N = F0 + S0`, `S_NR = S0`, and
  `S_R = S0 + R1 + R2 + R3` for every direction. Their total is 5,263 attempts,
  with 2,752 successes before repair and 4,536 after repair (gain: 33.90 pp).
  `F0` corresponds to the archived `effective_failed_total`; tf2pt and tf2pd
  combine the explicitly listed batches. The execution summaries are followed
  by the author-confirmed manual semantic cross-check.

## Reproducing the tables

Run these commands in the repository root with Python 3.9 or later. Both
commands use the standard library and read the archived records offline.

```sh
python paper-data/reproduce.py
python paper-data/verify.py
```

[reproduce.py](reproduce.py) compares Tables I-VII byte for byte with the
published CSVs. To export the calculations independently, run
`python paper-data/reproduce.py --output-dir outputs/tables` with a fresh
output directory. Keep the full checkout so the scripts can read the original
logs, adjudications and baseline ledger.

- **I** counts each `issue_*.md` report and each `candidate_*.md` exclusion
  example once within its framework. The false-alarm percentage is the number
  of exclusion examples divided by all case documents, multiplied by 100.
  The total pools counts across frameworks. The seven examples illustrate
  exclusion reasons. Their individual correspondence to the original review
  decisions is unverified. Run `python paper-data/calculations/candidate_validation.py`
  to print this table alone.
- **II** extracts the 30 manual classifications from the archived
  [table definitions](provenance/paper_tables.tex). The archive does not
  establish a mapping from paper IDs to public issues.
- **III** counts completed cases in the ten PyTorch converter logs and uses
  the two TensorFlow runs. Each pooled gain uses the pooled denominator.
- **IV** [joins executable targets](calculations/migration.py) to the source cohorts by method and case ID.
  [Execution reviews](migration/execution_reviews.csv) contain historical
  audit labels and target SHA-256 digests for CRAFT, both CrossProbe variants,
  TensorScope and XAMT. TensorFlow-source digests use LF line endings.
  PyTorch-source digests use the recorded bytes. The calculation applies the
  [final decisions](../experiments/craft_vs_crossprobe/tensorflow2pytorch/results/human_adjudication.json)
  before counting preserved intent. The remaining methods use their selected
  first-candidate or native reviews.
- **V** [counts each row](calculations/migration.py) of [request usage](cost/request_usage.csv) once,
  including retries and failures. Identical usage values can represent distinct
  dispatches. Blank token fields mean no usage receipt. DLLens and MirrorFuzz
  use formal first-candidate dispatches in the [baseline ledger](../baselines/reports/task_usage/2026-12-09-audit/request_ledger.json).
  Token totals cover known usage only. The three local adaptations make no
  generative requests.
- **VI and VII** share [execution batches](repair/index.json). The
  [calculation](calculations/repair.py) checks the PT-to-PD counts against
  the [operator logs](../pt_pd_test/pt_pd_log_1/) and pools counts before
  calculating rates. Execution records alone cannot
  establish semantic validity.

See [coverage](provenance/coverage.csv) for the scope of the evidence.

## Offline verification

Run `python3 verify.py` from this directory (Python standard library only).
It checks file and archive-member hashes, cohort membership, per-case E/P
totals, selected review labels, repair and ablation arithmetic, converter
records, and table totals. No framework installation or paid API call is used.
See [sources](provenance/sources.json) for original paths, revisions, hashes,
and selection rules, and [paper metadata](provenance/paper.json) for the exact
manuscript snapshot. `provenance/paper_tables.tex` preserves only the seven
active table definitions.
