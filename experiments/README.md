# CRAFT baseline results and source datasets

[Baseline reproduction code and run instructions](code/README.md)

## Fixed-source migration

The TensorFlow → PyTorch comparison uses 805 source-executable cases from 1,053 TensorFlow seeds. The PyTorch → TensorFlow comparison uses 700 source-executable cases from 988 sampled FreeFuzz candidates. Within each direction, all methods receive the same case IDs and frozen inputs. [Source datasets and fixture layout](data/README.md)

Each entry gives the executable target count **S**, the success rate **S/N**, and the core test intent preservation count **P**. S requires native execution on the frozen input. P counts executable targets labeled `preserved` under the original intent review protocol.

| Method | TensorFlow → PyTorch (N = 805) | PyTorch → TensorFlow (N = 700) |
| --- | ---: | ---: |
| CRAFT, merged after targeted retries | 691 / 85.84% / 626 | 597 / 85.29% / 511 |
| CRAFT, before targeted retries | 586 / 72.80% / 525 | 490 / 70.00% / 407 |
| CrossProbe, Flash automatic matching | 597 / 74.16% / 559 | 478 / 68.29% / 367 |
| TensorScope, fixed-input adaptation | 375 / 46.58% / 343 | 337 / 48.14% / 282 |
| XAMT 2025, fixed-input adaptation | 251 / 31.18% / 150 | 142 / 20.29% / 100 |
| CrossProbe, local BERT reproduction | 441 / 54.78% / 418 | 176 / 25.14% / 153 |

The merged CRAFT rows combine the earlier successes with targeted retries on 219 previous failures in TensorFlow → PyTorch and 210 in PyTorch → TensorFlow. The PyTorch → TensorFlow total retains the original review labels, including the known `torch.fmod` adjudication error for `pttf-e75f3f10a185bac8`.

CrossProbe Flash uses an automatic replacement matcher. The TensorFlow → PyTorch BERT matcher failed the semantic quality check and its result serves as a diagnostic. TensorScope and XAMT use implementations of the published mechanisms adapted to the same frozen source cases. The migration runs used TensorFlow 2.20.0 and PyTorch 2.7.1 on CPU. The per-case CSVs use 0/1 flags for S and P.

## Results by comparison

| Comparison | TensorFlow → PyTorch | PyTorch → TensorFlow |
| --- | --- | --- |
| CRAFT vs CrossProbe | [Results](craft_vs_crossprobe/tensorflow2pytorch/results/) | [Results](craft_vs_crossprobe/pytorch2tensorflow/results/) |
| CRAFT vs Gandalf | [805-case migration](craft_vs_gandalf/tensorflow2pytorch/migration_results/) · [Separate fixed suite](craft_vs_gandalf/tensorflow2pytorch/results/) | [Local migration results](craft_vs_gandalf/pytorch2tensorflow/results/README.md) |
| CRAFT vs TensorScope | [Results](craft_vs_tensorscope/tensorflow2pytorch/results/) | [Results](craft_vs_tensorscope/pytorch2tensorflow/results/) |
| CRAFT vs XAMT | [Results](craft_vs_xamt/tensorflow2pytorch/results/) | [Results](craft_vs_xamt/pytorch2tensorflow/results/) |
| CRAFT vs DLLens adaptation | [Local migration results](craft_vs_dllens/tensorflow2pytorch/results/) | [Local migration results](craft_vs_dllens/pytorch2tensorflow/results/) |
| CRAFT vs MirrorFuzz adaptation | [Local migration results](craft_vs_mirrorfuzz/tensorflow2pytorch/results/) | [Local migration results](craft_vs_mirrorfuzz/pytorch2tensorflow/results/) |

## Gandalf fixed-suite comparison

CRAFT and the Gandalf TensorFlow/PyTorch components processed 45 frozen tasks covering 23 operator classes over ten runs per method. End-to-end numerical agreement with the reference was 370/450 (82.22%) for initial CRAFT, 411/450 (91.33%) for repaired CRAFT, and 410/450 (91.11%) for Gandalf components. The 95% paired run interval for the repaired CRAFT minus Gandalf difference was −0.89 to +1.33 percentage points. This experiment evaluates the fixed-suite processing flow. [Frozen tasks](data/gandalf/manifest.json) · [Per-case results](craft_vs_gandalf/tensorflow2pytorch/results/case_results.csv) · [Analysis](craft_vs_gandalf/tensorflow2pytorch/results/statistics.json)

[Outcome metrics](craft_vs_gandalf/tensorflow2pytorch/results/main_outcomes.md) · [Coverage](craft_vs_gandalf/tensorflow2pytorch/results/fixed_coverage.md) · [Processing cost](craft_vs_gandalf/tensorflow2pytorch/results/processing_cost.md) · [Failure counts](craft_vs_gandalf/tensorflow2pytorch/results/failure_counts.md)

## Additional local fixed-source adaptations

All three additional PT→TF campaigns have 700 terminal case records from the same frozen source cohort. S counts executable targets; P counts targets judged to preserve test intent. Two independent agents reviewed all 1,218 distinct source/target programs, including DLLens's 70 different first-attempt programs. The initial labels came from agents; the remaining uncertain programs subsequently received a separately recorded human final judgment. The original fuzzing/DQN systems were not reproduced end to end by these migration adaptations. The PT→TF results are:

| Adaptation | First S | First P | Final S | Final P | Final uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| DLLens counterpart prompt | 573/700 | 457/700 | 656/700 | 532/700 | 0 |
| Gandalf native interpreter | 94/700 | 85/700 | 94/700 | 85/700 | 0 |
| MirrorFuzz matcher and local migration prompt | 271/700 | 105/700 | 398/700 | 167/700 | 0 |

Gandalf has one native stage and no LLM feedback; its first/final values refer to the same targets. DLLens and MirrorFuzz allow at most one feedback attempt. Uncertain judgments are excluded from P and are not established semantic failures. Full paired reviews, self-corrections, adjudications and evidence are retained.

DLLens extends the original API discovery scope. Applying its original source-side discovery filter to the same run gives S=470→539 and P=389→455, retaining 700 as the denominator. This is a scope projection, not a complete original DLLens reproduction. MirrorFuzz uses the official matcher with locally reconstructed BGE-M3 caches and a declared top-1 retrieval assumption. Network and user interruptions remain recorded; unknown token usage is not filled with zero.

The two reviewers share a model family and paths may reveal the method. The parent adjudicator also participated in the local adaptation. Historical CRAFT P has not been re-audited through this process, and historical total usage is incomplete. Shared model/version/cases do not establish equal total cost or a strict ranking.

[Unified results and provenance](../baselines/reports/fixed700/comparison.md) · [Implementation differences and protocol](../baselines/FIXED700.md) · [Review provenance](../baselines/reports/fixed700/intent_reviews/REVIEW_PROVENANCE.md) · [Server requirements](../baselines/SERVER_FIXED700.md)

The TF→PT campaigns completed all 805 cases on 2026-12-08. Two independent agents reviewed all 1,287 distinct executable programs (DLLens 713, Gandalf 184, MirrorFuzz 390); 15 disagreements received separately recorded adjudications. First and final code are reviewed separately when different.

| Adaptation | First S | First P | Final S | Final P | Final uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| DLLens counterpart prompt | 457/805 | 390/805 | 667/805 | 587/805 | 0 |
| Gandalf native interpreter | 184/805 | 169/805 | 184/805 | 169/805 | 0 |
| MirrorFuzz matcher and local migration prompt | 349/805 | 210/805 | 390/805 | 230/805 | 0 |

DLLens's original discovery scope covers 788/805 cases. Its scope projection gives S=449→658 and P=390→586, retaining the full denominator. MirrorFuzz uses an official matcher with locally rebuilt BGE-M3 caches and a local migration prompt; the suggested top-1 API is not enforced, so equivalent native compositions are allowed. Gandalf reuses the existing native adapter without DQN search; the separate 45×10 suite remains unchanged.

A local checker error was corrected before the final campaign. Exact request payloads reused prior responses; unknown responses were not resent, and unused old feedback costs remain in the API ledger. Final static-gate rejections affected 68 DLLens and 368 MirrorFuzz cases. Historical CRAFT was not rerun through that gate, so S differences include execution-interface effects. The shared cohort, model and framework versions do not establish equal total budgets; historical P remains separately sourced.

[TF→PT unified comparison](../baselines/reports/fixed805/comparison.md) · [Protocol and implementation boundaries](../baselines/FIXED805.md) · [Review provenance](../baselines/reports/fixed805/intent_reviews/REVIEW_PROVENANCE.md) · [Failure categories](../baselines/reports/fixed805/failure_analysis.md) · [Both directions](../baselines/reports/directional_comparison/README.md) · [Baseline API token usage](../baselines/reports/task_usage/2026-12-08/README.md)

Current P includes the [2026-12-09 observable-output policy revision](../baselines/reports/output_policy_20261209/README.md): two independent agents re-reviewed 50 affected programs across both directions and all three adaptations. Previous judgments and raw execution archives remain available. This revision adds no generation requests and does not harmonize historical CRAFT review provenance.

The [2026-12-10 human adjudication](../baselines/reports/human_adjudication_20261210/README.md) resolves all 93 distinct remaining uncertain programs (91 final and two first-only): numbered case 88, MirrorFuzz PT→TF `torch.unsqueeze`, is preserved; the other 92 are changed. This is one user’s overall judgment, without a supplied per-dimension checklist or per-program technical rationale. The archived agent judgments remain in `previous_review`. Only final MirrorFuzz PT→TF P increases, from 166 to 167; S, generation costs, and CRAFT results are unchanged.

The same user subsequently adjudicated two additional TF→PT `tf.clip_by_value` programs (`tfpt-5e21b26016dfb6ac`), belonging to CRAFT and CrossProbe Flash, as preserved. They are outside the 93-program numbered set. CRAFT’s completed P becomes 626/805 and Flash’s P becomes 559/805, both with U=0. CRAFT’s earlier checkpoint reuses the identical candidate and becomes P=525; it is not a separate method. The [supplemental materials and exact decisions](../baselines/reports/human_adjudication_20261210/historical_adjudications.json) retain the previous labels and numeric disagreement. No S, code, cost, or other historical intent label changed.
