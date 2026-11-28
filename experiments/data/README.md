# Baseline source datasets

## TensorFlow

The structured seed file contains 1,053 cases covering 210 TensorFlow APIs. Its contents match the original CRAFT file at the pinned commit after line-ending normalization. This directory preserves the exact bytes used in the experiments. The candidate index records the original case ID, source API, seed index, and source preflight status. Retrieve the seed as `test_cases[api]["test_cases"][seed_index]`. The 805 eligible cases span 178 APIs. [Seed file](tensorflow/tf_test_cases.json) · [Candidate index](tensorflow/source_cases.jsonl) · [Original CRAFT file](https://github.com/SSCT-Lab/craft/blob/1cd755c93aaf47b38e5a531f4cd8c263abd063fb/tf_pt_test/data/tf_test_cases.json)

## PyTorch

The Canonical Extended JSON Lines export contains the 465 API documents from the MongoDB database `freefuzz-torch`, collection `argVS`. The MongoDB 8.0.12 export, sorted by API and serialized with sorted keys, matches both the frozen CRAFT snapshot and the official FreeFuzz BSON document for document. The export retains each MongoDB object ID and BSON type.

Under the legacy CRAFT sampling rule, each API contributes as many candidates as its longest argument list, with a minimum of one. The candidate index identifies the 988 cases selected using the three-candidate cap, and records the 700 cases spanning 350 APIs that passed source preflight. `case_index` is the zero-based argument-list index within the document identified by `document_id`. Shorter nonempty argument lists use their last value when the index exceeds their length. [MongoDB export](pytorch/freefuzz-torch.argVS.jsonl) · [Candidate index](pytorch/source_cases.jsonl) · [Export verification](pytorch/mongo_export_verification.json) · [FreeFuzz upstream BSON](https://github.com/ise-uiuc/FreeFuzz/blob/ffdbe492ae7439a88a4257b3abbce07dd43e65d9/dump/freefuzz-torch/argVS.bson)

## Frozen fixtures

Find a case ID in either candidate index. For each eligible case, `fixture.archive` and `fixture.prefix` identify the archive and the directory to extract. `fixture.sha256` lists the hash of every member in that case directory.

- TensorFlow fixtures contain `source.py`, `source.npz`, `frozen_inputs.npz`, and `frozen_case.json`. The source script loads `source.npz` from the same directory.
- PyTorch fixtures contain `source.py`, `inputs.npz`, and `frozen_case.json`. When saved by the original execution, the native source output arrays and metadata are included as `outputs.npz` and `outputs.json`.

The full candidate indexes retain every source preflight status. Use the raw seed file or MongoDB export to inspect candidates that did not enter the comparison. [File and cohort manifest](manifest.json)

## Gandalf

The fixed suite includes a manifest and locked arrays for 45 TensorFlow source tasks and their reference outputs, spanning 23 operator classes. The manifest also records the 36 candidates excluded from that suite. [Fixed-suite manifest](gandalf/manifest.json) · [Input lock](gandalf/lock.json) · [Arrays](gandalf/arrays/)
