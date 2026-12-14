# CRAFT — data for the current TSE manuscript

This branch contains the experiment data selected for manuscript commit
`466846b521ee68640fbee3c6acfefa6950985e74` (2026-12-10).
The source repository snapshot is
`7f5c2d46a70d9ff96d1ce4cb2f49e18bd935662f`.
It is a data-only branch, with a small offline verification utility.

| Paper table | Data | Supporting records |
| --- | --- | --- |
| I — candidate validation | [CSV](tables/01_candidate_validation.csv) | Manuscript-reported counts: 37 candidates, 30 retained |
| II — bug summary | [CSV](tables/02_bug_summary.csv) | 30 manuscript classifications and maintainer statuses |
| III — traditional converters | [CSV](tables/03_traditional_conversion.csv) | Matching [TF→PT and TF→PD run records](conversion/) |
| IV — fixed-source migration | [CSV](tables/04_fixed_source_migration.csv) | [12,040 method/case records](migration/index.json), [1,505 frozen source cases](sources/) |
| V — generation cost | [CSV](tables/05_generation_cost.csv) | [Selected usage totals and provenance](cost/selected_usage.json) |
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

## Record availability

[Coverage](provenance/coverage.csv) distinguishes archived evidence from
manuscript transcriptions. The matching per-report issue/reproduction index
for Table II, per-candidate audit records for Table I, PT→TF/PT→PD converter
run records for Table III, and request-level ledgers for the CRAFT/CrossProbe
cost rows were not located in the inspected repositories. Their manuscript
values are preserved as reported aggregates, without substituting older
incompatible runs or inventing case-level evidence. Some repair directions
have only aggregate records. A source fixture plus a result label is not a
complete rerunnable implementation of every method.

The branch snapshot excludes old CRAFT checkpoints, DLLens/MirrorFuzz feedback
results, the separate 45-task native-component study, MindSpore experiments,
obsolete analyses, implementation code, model caches, and working notes.
Earlier repository history remains accessible in the parent commits.

## Offline verification

Run `python3 verify.py` from this directory (Python standard library only).
It checks file and archive-member hashes, cohort membership, per-case E/P
totals, selected review labels, repair and ablation arithmetic, converter
records, and table totals. No framework installation or paid API call is used.
See [sources](provenance/sources.json) for original paths, revisions, hashes,
and selection rules, and [paper metadata](provenance/paper.json) for the exact
manuscript snapshot. `provenance/paper_tables.tex` preserves only the seven
active table definitions.
