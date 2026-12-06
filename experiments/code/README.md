# Baseline reproduction code

Each method directory contains the implementation, configuration, command-line tools, and component tests for the fixed-input CRAFT comparison.

| Baseline | Reproduction guide |
| --- | --- |
| CrossProbe | [Flash and local BERT matching](crossprobe/README.md) |
| TensorScope | [Conversion, joint constraints, and native execution](tensorscope/README.md) |
| XAMT 2025 | [API matching, input alignment, and variance-guided generation](xamt/README.md) |
| Gandalf | [Native interpreter adapters and the fixed operator suite](gandalf/README.md) |
| DLLens fixed-source adaptation | [Pinned counterpart prompt, bounded feedback, and scope differences](../../baselines/FIXED700.md) |
| MirrorFuzz fixed-source adaptation | [Official matcher, reconstructed BGE cache, and local migration prompt](../../baselines/FIXED700.md) |

Run the commands in each guide from the repository root. Install the dependencies listed for the selected method, then specify an output directory outside `experiments/code/`. Source fixtures come from the [published dataset](../data/README.md). `shared/` contains common fixture readers, target execution, and intent-review utilities. The [experiment index](../README.md) links to the published comparison results.

The baseline implementations follow the paper mechanisms and use CRAFT's fixed source cases. The method guides identify the upstream components, locally implemented adapters, external assets, and any live model calls.
