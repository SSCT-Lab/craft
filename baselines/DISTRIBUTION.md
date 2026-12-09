# Baseline artifact distribution

This increment reuses the source datasets and reproduction packages already
published at CRAFT commit `1c1c5349edcad9910c15ea9e2511880324ad278d`.
It adds the local fixed-source DLLens, Gandalf, and MirrorFuzz campaigns and their
code, configuration, per-case results, review records, and evidence manifests.
The original framework tests and historical baseline results remain separate.

## Git contents and release assets

Git stores the code, documentation, dependency/source locks, structured results,
review decisions, and manifests. Per-program review materials are kept in the
intent-review archive rather than duplicated in Git; some of those JSON files
embed upstream operator source. The eleven compressed evidence archives (five
PT→TF archives and six TF→PT archives, including the invalid-checker evidence) are
excluded from Git to avoid growing repository history with large binary updates.
`release_assets.json` records each archive's unique asset name, byte count,
SHA256, verification manifest, and expected repository-relative location.
The historical PT→TF archive bytes and evidence manifests have not been rewritten.
The TF→PT correction archive is explicitly invalid as a benchmark result; it
preserves the original requests and checker source needed to reconcile costs.

The release manifest currently says `not_published`. Its proposed tag is a
publication plan, not an existing download URL. Before publishing, update the
manifest to the actual tag and availability only after the assets are accessible.
Do not label an incomplete release as containing all reproducibility evidence.

The PT→TF intent-review archive contains 47 Gandalf source files and 32 PyTorch,
TensorFlow, or Keras source files used in the original review. Gandalf's pinned
repository did not identify a redistribution license. Review the redistribution
terms and required notices before publishing that archive, including the source
embedded in its review-material JSON files. The TF→PT review archive also embeds
Gandalf operator source and is subject to the same publication check. An alternative is a
separately labeled derived bundle that retrieves third-party files from pinned
upstream sources and verifies their hashes. Keep the original archive and its
manifest unchanged; a derived bundle needs its own manifest and checksum.

Do not upload `vendor/`, `recovered/`, `work/`, live `runs/`, virtual environments,
model weights, API-key files, or local server configurations. Fetch pinned
upstream sources with the existing commands instead.

## Restore and verify evidence

Once a release has actually been published, download its named assets to a
separate directory. For example, with GitHub CLI installed:

```sh
gh release download ACTUAL_TAG --repo SSCT-Lab/craft --pattern 'fixed*-evidence.tar.gz' --dir /tmp/craft-baseline-assets
```

From the repository root, restore downloaded files only after checking their
size and digest. This step copies archives; it does not extract or execute them:

```python
from pathlib import Path
import hashlib
import json
import shutil

root = Path.cwd()
downloads = Path('/tmp/craft-baseline-assets')
manifest = json.loads((root / 'baselines/release_assets.json').read_text())
for asset in manifest['assets']:
    source = downloads / asset['asset_name']
    if not source.is_file():
        print('Unavailable:', asset['asset_name'])
        continue
    payload = source.read_bytes()
    if len(payload) != asset['bytes'] or hashlib.sha256(payload).hexdigest() != asset['sha256']:
        raise ValueError('Changed asset: ' + asset['asset_name'])
    target = root / asset['restore_path']
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != asset['sha256']:
            raise ValueError('Refusing to replace existing evidence: ' + str(target))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
```

Verify any restored archive against its member manifest, for example:

```sh
python3 -m baselines.fixed700_evidence verify --output experiments/craft_vs_dllens/pytorch2tensorflow/results
python3 -m baselines.fixed700_evidence verify --output experiments/craft_vs_gandalf/pytorch2tensorflow/results
python3 -m baselines.fixed700_evidence verify --output experiments/craft_vs_mirrorfuzz/pytorch2tensorflow/results
python3 -m baselines.fixed700_evidence verify --output baselines/reports/fixed700/source_replay
python3 -m baselines.fixed700_evidence verify --output baselines/reports/fixed700/intent_reviews/evidence_bundle
python3 -m baselines.fixed805_evidence verify --output experiments/craft_vs_dllens/tensorflow2pytorch/results
python3 -m baselines.fixed805_evidence verify --output experiments/craft_vs_gandalf/tensorflow2pytorch/migration_results
python3 -m baselines.fixed805_evidence verify --output experiments/craft_vs_mirrorfuzz/tensorflow2pytorch/results
python3 -m baselines.fixed805_evidence verify --output baselines/reports/fixed805/source_replay
python3 -m baselines.fixed805_evidence verify --output baselines/reports/fixed805/intent_reviews/evidence_bundle
python3 -m baselines.fixed805_evidence verify --output baselines/reports/fixed805/harness_v2
```

Verification hashes the archive and every member without relying on the
experimenter's original absolute paths. The existing offline target replay entry
point for DLLens/MirrorFuzz reads the restored archive and the published frozen
fixtures; see `FIXED700.md` and `FIXED805.md`. They require the documented framework
environment. The TF→PT entry point is `baselines.fixed805_replay`; it restores one
source fixture, executes the original TF source and archived PyTorch target, and
makes no model request. Its result is a new offline replay, not a replacement for
the original campaign or an independent semantic review.

## Historical path and review limitations

Original manifests and reviews retain absolute evidence paths to preserve their
byte-level identity. Use `original_path` in the archive manifests to locate the
corresponding member. Do not execute archived commands or recreate arbitrary
absolute paths automatically.

`fixed700_review_finalize.py`, `reports/fixed700/verify_final_results.py`,
`fixed805_review_finalize.py`, and `verify_fixed805.py` are
author-environment workflows: they access those original absolute paths. Their
historical success records do not mean they can be rerun unchanged in a fresh
clone. Portable archive validation above checks file integrity, while full
cross-machine re-adjudication requires an explicit path resolver or a separately
generated working copy with preserved original records. Neither operation turns
the agent reviews into human gold labels.

## Local verification

The full test suite additionally requires NumPy, `z3-solver`, PyTorch, and
TensorFlow. Use the documented isolated environments rather than assuming that a
Python installation capable of running the setup CLI also has these test
dependencies. Missing `z3-solver` is a dependency error, not an algorithm failure.

```sh
python3 -m unittest discover -s baselines/tests -v
```

Tests requiring upstream checkouts are skipped when those sources have not been
fetched. The suite uses local fixtures rather than paid model requests. Dependency
and framework requirements remain documented in the baseline guides; the complete
original fuzzing systems still have the stated artifact gaps.
