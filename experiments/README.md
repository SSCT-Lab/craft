# CRAFT baseline results and source datasets

[Baseline reproduction code and run instructions](code/README.md)

## Fixed-source migration

The TensorFlow → PyTorch comparison uses 805 source-executable cases from 1,053 TensorFlow seeds. The PyTorch → TensorFlow comparison uses 700 source-executable cases from 988 sampled FreeFuzz candidates. Within each direction, all methods receive the same case IDs and frozen inputs. [Source datasets and fixture layout](data/README.md)

Each entry gives the executable target count **S**, the success rate **S/N**, and the core test intent preservation count **P**. S requires native execution on the frozen input. P counts executable targets labeled `preserved` under the original intent review protocol.

| Method | TensorFlow → PyTorch (N = 805) | PyTorch → TensorFlow (N = 700) |
| --- | ---: | ---: |
| CRAFT, merged after targeted retries | 691 / 85.84% / 625 | 597 / 85.29% / 511 |
| CRAFT, before targeted retries | 586 / 72.80% / 524 | 490 / 70.00% / 407 |
| CrossProbe, Flash automatic matching | 597 / 74.16% / 558 | 478 / 68.29% / 367 |
| TensorScope, fixed-input adaptation | 375 / 46.58% / 343 | 337 / 48.14% / 282 |
| XAMT 2025, fixed-input adaptation | 251 / 31.18% / 150 | 142 / 20.29% / 100 |
| CrossProbe, local BERT reproduction | 441 / 54.78% / 418 | 176 / 25.14% / 153 |

The merged CRAFT rows combine the earlier successes with targeted retries on 219 previous failures in TensorFlow → PyTorch and 210 in PyTorch → TensorFlow. The PyTorch → TensorFlow total retains the original review labels, including the known `torch.fmod` adjudication error for `pttf-e75f3f10a185bac8`.

CrossProbe Flash uses an automatic replacement matcher. The TensorFlow → PyTorch BERT matcher failed the semantic quality check and its result serves as a diagnostic. TensorScope and XAMT use implementations of the published mechanisms adapted to the same frozen source cases. The migration runs used TensorFlow 2.20.0 and PyTorch 2.7.1 on CPU. The per-case CSVs use 0/1 flags for S and P.

## Results by comparison

| Comparison | TensorFlow → PyTorch | PyTorch → TensorFlow |
| --- | --- | --- |
| CRAFT vs CrossProbe | [Results](craft_vs_crossprobe/tensorflow2pytorch/results/) | [Results](craft_vs_crossprobe/pytorch2tensorflow/results/) |
| CRAFT vs Gandalf | [Fixed-suite results](craft_vs_gandalf/tensorflow2pytorch/results/) | [Local migration results](craft_vs_gandalf/pytorch2tensorflow/results/README.md) |
| CRAFT vs TensorScope | [Results](craft_vs_tensorscope/tensorflow2pytorch/results/) | [Results](craft_vs_tensorscope/pytorch2tensorflow/results/) |
| CRAFT vs XAMT | [Results](craft_vs_xamt/tensorflow2pytorch/results/) | [Results](craft_vs_xamt/pytorch2tensorflow/results/) |
| CRAFT vs DLLens adaptation | Not run | [Local migration results](craft_vs_dllens/pytorch2tensorflow/results/) |
| CRAFT vs MirrorFuzz adaptation | Not run | [Local migration results](craft_vs_mirrorfuzz/pytorch2tensorflow/results/) |

## Gandalf fixed-suite comparison

CRAFT and the Gandalf TensorFlow/PyTorch components processed 45 frozen tasks covering 23 operator classes over ten runs per method. End-to-end numerical agreement with the reference was 370/450 (82.22%) for initial CRAFT, 411/450 (91.33%) for repaired CRAFT, and 410/450 (91.11%) for Gandalf components. The 95% paired run interval for the repaired CRAFT minus Gandalf difference was −0.89 to +1.33 percentage points. This experiment evaluates the fixed-suite processing flow. [Frozen tasks](data/gandalf/manifest.json) · [Per-case results](craft_vs_gandalf/tensorflow2pytorch/results/case_results.csv) · [Analysis](craft_vs_gandalf/tensorflow2pytorch/results/statistics.json)

[Outcome metrics](craft_vs_gandalf/tensorflow2pytorch/results/main_outcomes.md) · [Coverage](craft_vs_gandalf/tensorflow2pytorch/results/fixed_coverage.md) · [Processing cost](craft_vs_gandalf/tensorflow2pytorch/results/processing_cost.md) · [Failure counts](craft_vs_gandalf/tensorflow2pytorch/results/failure_counts.md)

## Additional local fixed-source adaptations

All three additional PT→TF campaigns have 700 terminal case records from the same frozen source cohort. S counts executable targets; P counts targets judged to preserve test intent. Two independent agents reviewed all 1,218 distinct source/target programs, including DLLens's 70 different first-attempt programs. These are agent labels, not human gold labels. The original fuzzing/DQN systems were not reproduced end to end by these migration adaptations.

| Adaptation | First S | First P | Final S | Final P | Final uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| DLLens counterpart prompt | 573/700 | 457/700 | 656/700 | 531/700 | 49 |
| Gandalf native interpreter | 94/700 | 70/700 | 94/700 | 70/700 | 15 |
| MirrorFuzz matcher and local migration prompt | 271/700 | 105/700 | 398/700 | 166/700 | 39 |

Gandalf has one native stage and no LLM feedback; its first/final values refer to the same targets. DLLens and MirrorFuzz allow at most one feedback attempt. Uncertain judgments are excluded from P and are not established semantic failures. Full paired reviews, self-corrections, adjudications and evidence are retained.

DLLens extends the original API discovery scope. Applying its original source-side discovery filter to the same run gives S=470→539 and agent P=389→454, retaining 700 as the denominator. This is a scope projection, not a complete original DLLens reproduction. MirrorFuzz uses the official matcher with locally reconstructed BGE-M3 caches and a declared top-1 retrieval assumption. Network and user interruptions remain recorded; unknown token usage is not filled with zero.

The two reviewers share a model family and paths may reveal the method. The parent adjudicator also participated in the local adaptation. Historical CRAFT P has not been re-audited through this process, and historical total usage is incomplete. Shared model/version/cases do not establish equal total cost or a strict ranking.

[Unified results and provenance](../baselines/reports/fixed700/comparison.md) · [Implementation differences and protocol](../baselines/FIXED700.md) · [Review provenance](../baselines/reports/fixed700/intent_reviews/REVIEW_PROVENANCE.md) · [Server requirements](../baselines/SERVER_FIXED700.md)
