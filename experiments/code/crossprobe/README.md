# CrossProbe fixed-input reproduction

The TensorFlow and PyTorch adapters implement CrossProbe-style API matching, screening, and one-shot migration on the shared CRAFT source cases. Qwen Flash supplies the automatic matching variant. The second variant uses a locally fine-tuned BERT encoder and is reported as a diagnostic reproduction. Both variants use `qwen-plus-2025-12-01` for migration. The original CrossProbe experiments used a different benchmark and model.

Run the commands below from the reconstructed workspace with `experiments/`, `component/`, and `tf_pt_test/` at its root. Use a short workspace path on Windows because the upstream runners enforce a native artifact path length limit. Python 3.10.18 was used for the recorded runs. Install `requirements-crossprobe.txt` in the CPU method environment and use `requirements-crossprobe-bert.txt` for a separate alignment environment when needed.

```powershell
$py = (Get-Command python).Source
$bert = $py # Or set this to the absolute path to the alignment Python executable.
$cp = 'experiments/craft_vs_crossprobe'
& $py "$cp/configure.py" --method-python $py --alignment-python $bert
```

`configure.py` updates only the workspace config files. By default, the full runner regenerates migration outputs for all eligible cases. For a historical replay with the verified migration pilot records available in their original layout, pass `--keep-pilot-references`. Matcher preparation still uses the paper-guided Flash pilot alignment decisions as described below.

Set `CRAFT_CROSSPROBE_API_KEY` for TensorFlow → PyTorch and `CRAFT_PT2TF_API_KEY` for PyTorch → TensorFlow in the launching process when you reach a live provider command. Source preflight, tests, and BERT training do not require either variable. Live provider responses and review outcomes can differ in a new run.

## TensorFlow → PyTorch

### Source preparation and Flash matching

Place the published TensorFlow seeds at `tf_pt_test/data/tf_test_cases.json`. The reference bytes are in the [source data release](https://github.com/SSCT-Lab/craft/blob/1cd755c93aaf47b38e5a531f4cd8c263abd063fb/tf_pt_test/data/tf_test_cases.json). The published benchmark data copy preserves the exact experiment bytes. This package includes the original CRAFT mapping and native helper used by the fixed-source materializer.

```powershell
$tf = "$cp/tensorflow2pytorch"
$full = "$tf/full3_20261117"
$pilot = "$tf/extensions/matcher_ablation_20261117"
$docs = "$tf/data/crossprobe_public_docs_v2.json"
$anchors = "$tf/data/anchor_reviewed_v2.json"
$seeds = 'tf_pt_test/data/tf_test_cases.json'

& $py -B "$tf/code/prepare_data.py" --prepare
& $py -B "$tf/code/prepare_data.py" --materialize --preflight --fill-pilot --split pilot
& $py -B "$full/code/prepare_full.py" --all --batch-size 50 --workers 4
& $py -B "$tf/code/alignment.py" collect --tf-apis $seeds --output $docs
& $py -B "$tf/code/alignment.py" anchors --docs $docs --output "$tf/data/anchor_candidates.json"
```

Review the candidate same-name pairs against both public APIs and save the reviewed copy to `$anchors`. Use the `reviewed` and `approved` fields in the candidate schema. The matcher and training use pairs that have both fields set to true. The `reason` field records the evidence behind each decision. The original corpus used 192 approved anchors. The source fingerprint and anchor review process are described in the [reconstruction notes](tensorflow2pytorch/docs/CROSSPROBE_RECONSTRUCTION.md).

```powershell
$pilotApis = Get-Content "$tf/data/pilot_materialized.json" -Raw | ConvertFrom-Json
$pilotApis | ForEach-Object tf_api | ConvertTo-Json -AsArray | Set-Content "$tf/data/pilot_apis.json" -Encoding utf8NoBOM

& $py -B "$pilot/code/matcher_variants.py" --variant crossprobe_qwen_auto --matching-model qwen-flash `
    --pilot-apis "$tf/data/pilot_apis.json" --docs $docs --anchors $anchors `
    --output-dir "$pilot/inputs/crossprobe_qwen_auto_flash"
& $py -B "$full/code/prepare_matchers.py" --variant flash210 `
    --output-dir "$full/inputs/crossprobe_qwen_auto_flash210"
```

### BERT matching and full migration

Populate the alignment environment's Hugging Face cache with the public `bert-base-uncased` model, or pass a local model directory with `--encoder`. Availability of the public base model is separate from availability of the historical fine-tuned weights. The commands below train and build a new diagnostic match table. The historical run used the earlier base embedding cache with `--initial-embeddings`.

```powershell
$modelDir = "$tf/data/alignment_encoder_v3"
$bertTable = "$tf/inputs/crossprobe_alignment_v3"
& $bert -B "$tf/code/alignment_encoder.py" train --docs $docs --anchors $anchors --output $modelDir
& $bert -B "$tf/code/alignment_encoder.py" build --docs $docs --anchors $anchors `
    --model-dir $modelDir --tf-apis $seeds --output "$bertTable/mapping.csv"
```

For a new BERT mapping, independently review its semantic quality. Save `quality_review.json` in `$bertTable` with `passed`, `mapping_sha256`, and `training_manifest_path`, using the actual `mapping.csv` hash and the absolute path of the generated `training_manifest.json`. Include the audit evidence with that decision. The preparation process checks the training manifest and checkpoint hashes and allows a semantically failed mapping only in this diagnostic group.

```powershell
& $py -B "$full/code/prepare_matchers.py" --variant bert210 `
    --output-dir "$full/inputs/crossprobe_bert_v3_diagnostic210"
$env:PYTHONPATH = "$tf/code;$pilot/code"
& $py -B -c "from craft_mapping_completion import build_audit_report; build_audit_report()"
Remove-Item Env:PYTHONPATH
& $py -B "$full/code/prepare_craft_docs.py"
& $py -B "$full/code/run_full.py" --phase verify
& $py -B "$full/code/run_full.py" --phase run --run-name fresh --max-batches 1
# Continue the same run when ready.
& $py -B "$full/code/run_full.py" --phase run --run-name fresh --resume
```

The full runner prepares reports and review templates in `full3_20261117/results/<run-name>/`. Follow the [review workflow](tensorflow2pytorch/full3_20261117/docs/P_REVIEW_WORKFLOW.md), then run `--phase summarize --run-name fresh`. The CRAFT retries in `craft_fix_20261117/` and merge script in `craft_final_20261118/` consume prior campaign files and fixed cohorts. They are separate from the CrossProbe result generation.

## PyTorch → TensorFlow

Place `experiments/data/pytorch/freefuzz-torch.argVS.jsonl` at `experiments/pytorch2tensorflow_comparison/data/snapshots/freefuzz-torch.argVS.jsonl`. The checked-in checksum metadata applies to the canonical export. The [FreeFuzz dump](https://github.com/ise-uiuc/FreeFuzz/blob/ffdbe492ae7439a88a4257b3abbce07dd43e65d9/dump/freefuzz-torch/argVS.bson) is the original source. The general runner reads the JSONL snapshot with `pymongo`'s BSON utilities. The historical, checkpointed batch runners also use a live MongoDB export check and their original campaign inputs.

```powershell
& $py -B -m experiments.pytorch2tensorflow_comparison.code.run_experiment prepare --run-name fresh
& $py -B -m experiments.pytorch2tensorflow_comparison.code.run_experiment run --run-name fresh `
    --methods crossprobe_flash crossprobe_bert --max-batches 1
& $py -B -m experiments.pytorch2tensorflow_comparison.code.run_experiment summarize --run-name fresh `
    --methods crossprobe_flash crossprobe_bert
```

PyTorch → TensorFlow Flash matching builds its own direction-specific document pool. BERT matching uses the generated or supplied `$modelDir` and `$anchors` above to score the reverse direction. Use `--methods crossprobe_flash` if the BERT assets are still being prepared. For full migration, continue with the same run name and no `--max-batches` limit. See the [shared runner and review inputs](../pytorch2tensorflow_comparison/README.md) for recorded terminal artifacts, intent reviews, and summary coverage.

## Provenance and scope

- The original upstream CrossProbe source is [commit `7a413c2ab34e160f98b3d7751c960f447e9f5717`](https://github.com/CrossProbe2024/CrossProbe/tree/7a413c2ab34e160f98b3d7751c960f447e9f5717), with its [MIT license](https://github.com/CrossProbe2024/CrossProbe/blob/7a413c2ab34e160f98b3d7751c960f447e9f5717/LICENSE). The paper's [April 2025 Zenodo release](https://zenodo.org/records/15201811) has reference archive SHA-256 `c423f5e73fa80c64929147be2fa6cdbbb3f9b5f7f0ae8394856ba2e41b02dd80`. The local adapters run independently of these upstream notebooks and their benchmark corpus.
- The source materializer uses CRAFT's frozen `llm_enhanced_compare.py` (`4157f0ceb29a07316f6d544e5423c0564b93b53400b341a8f467db1520522f10`) and original TensorFlow → PyTorch mapping (`7fc46ce77ea9bca46870073d31e464aab66ffe80a0e8208eb997d7d4f20e638c`). The public seed SHA-256 used in the experiment was `0f93557b3839e76b612b6e462b3e4072292c511dbe1dd5f71d7936e109c6c2c9`.
- S counts executable target programs on the exact frozen inputs. P counts successful migrations judged to preserve the source test's core intent. Captured provider transcripts, raw upstream notebooks, and historical checkpoints are external to this source release. Recovering the historical BERT and Flash result identities requires their original frozen assets and response logs.
