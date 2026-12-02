# Full210 matching preparation

This isolated preparation belongs to the user-authorized full experiment with
three groups: completed-map CRAFT, automatic Qwen Flash CrossProbe-style
migration, and the frozen BERT V3 reconstruction diagnostic. It does not run V4
migration, alter old mappings/code/protocols, consult CRAFT target answers, or
select knowledge according to migration results.

## Fixed inputs and reuse

The source universe is the 210 distinct `tf_api` values in the existing
`data/all_cases.jsonl`. The loader uses only that field; target/CRAFT metadata in
the inventory is not alignment knowledge. The document corpus is the same frozen
`data/crossprobe_public_docs_v2.json`, and the same approved
`data/anchor_reviewed_v2.json` supplies the first approved same-name match per
source, exactly as in the pilot. Candidate retrieval uses the frozen
`candidate_retrieval.py`, limit12, and the unmodified `alignment_llm.PROMPT`,
JSON/schema/document checks and outside-candidate actual-document follow-up.

The complete original 12-API Flash matching artifact is imported from
`extensions/matcher_ablation_20261117/inputs/crossprobe_qwen_auto_flash`.
It contains six fixed anchors and six actual `qwen-flash` responses. The model
returned the alias rather than an immutable snapshot, which remains a
reproducibility limitation. Every original decision file is copied byte for
byte. The original record dictionaries, origin, 12-source provenance, conditions,
differences, composition and record digest are unchanged. Their CSV rows are
checked for exact field equality against the original CSV before full output can
be written. The original full matching directory, including all raw paid-request
ledgers, is externally hash locked.

`imported_pilot_lock.json` carries the full preparation's import provenance
separately. No 12-to-210 provenance mutation or `imported` origin rewrite is added
to original records. This preserves the old migration prompt context so the full
runner can independently verify whether each p1 result is reusable.

Only the other 198 source APIs are prepared. Their same-name anchors need no LLM
request; the remaining APIs use the fixed `qwen-flash` alias. No original pilot
request is reissued. No semantic decision is manually filled, corrected, removed
or weakened. The source and target API documents remain available to the later
CrossProbe distinction stage. Migration generation remains the fixed Qwen Plus
model; matching uses Flash only.

## Atomic state, response replay and availability

Each new API has an atomically replaced `decisions/<api_hash>.json`. A pending
record is durable before proposing its map. Each new provider request has its
source API, exact sanitized messages/parameters, call ID and
`dispatched_outcome_unknown` state durably written before network I/O. Complete
responses record model, response ID, raw response and available usage. No key is
written. The SDK and transport client use **zero automatic retries**.

The resume policy distinguishes three cases:

| Evidence | Resume behavior | Counts as a finished method disposition? |
|---|---|---|
| Complete original/imported or new decision | Reuse without another request | Yes |
| Complete paid response, process interrupted before saving its decision | Replay the actual ledger response after exact message/model/config comparison; only a genuinely necessary not-yet-dispatched follow-up may be new | After parsing/validation |
| HTTP failure, timeout/connection uncertainty, or dispatched request without known outcome | Remain pending; never automatically resend or call it unsupported | No; blocks matching readiness and all migration comparison |
| Actual response with invalid JSON/schema/documented API choice | Keep raw response and an explicit `model_response_invalid` terminal failure, publish no counterpart | Yes; screening failure remains in common N |

A request budget failure without dispatch is also pending. Unknown usage is
unknown, not zero. Provider failures are preparation/availability failures and
cannot become evidence that an LLM model achieved S=0. A later explicit recovery
of a failed/unknown request needs its own recorded decision; this CLI provides no
automatic retry switch. Resuming the same preparation does not replace or erase
any such ledger.

No counterpart is emitted for a pending or invalid-response record. An explicit
model `unsupported` or `uncertain` decision remains its actual semantic
disposition. All such APIs remain in the common downstream denominator. Missing
function names are not silently converted into incorrect mappings.

## Freeze and integrity

Progress snapshots include `mapping.csv`, `mapping_records.json`, `support.json`,
`matching_manifest.json`, metadata, the two outer preparation/variant manifests,
individual decisions and ledgers. They are not executable knowledge while any
API is pending. Once all210 are terminal and provider availability is established,
`FROZEN.json` binds the outer manifest hashes. The outer manifest binds every
local artifact and all original imported files/documents/inventory externally.
The frozen preparation is immutable; another call verifies it instead of
rebuilding or charging again.

`verify_matcher` checks the source universe, disposition count, freeze marker,
all local/external hashes, CSV/meta/matching-manifest lineage, actual response
evidence for invalid-schema dispositions, and absence of manual semantic
corrections. Its structural pass is not a statement that API families are
semantically correct or that a case will migrate with its intent intact. Those
are outcomes of the fixed downstream execution and independent intent audit.

## BERT210 diagnostic

The BERT preparation reads the existing
`inputs/crossprobe_alignment_v3/mapping.csv` with its 108 accepted mappings and
existing threshold. It performs no training, inference, score adjustment,
threshold adjustment or human counterpart repair. It preserves row values and
the old source/target docs, and records all210 mapped/unmapped dispositions.

Original CSV metadata, independent failed quality review, full fine-tuning
manifest and actual checkpoint-file hashes are verified and locked. The source
quality review is retained verbatim as JSON. Its failure is explicitly displayed
as `semantic_quality_passed=false`, `diagnostic_only=true`, and
`semantic_quality_blocks_execution=false`: this user-authorized diagnostic can
run after structural verification, but cannot be described as the unavailable
authors' original model or as a faithful completed paper reproduction.

## Interfaces and commands

The public functions are:

```python
prepare_flash210(inventory, docs_path, anchors_path, pilot_mapping_dir,
                 output_dir, client=None, workers=4, resume=True,
                 dry_run=False, retriever=None)
prepare_bert210(inventory, docs_path, frozen_mapping_dir, output_dir,
                training_manifest_path=None)
verify_matcher(output_dir, expected_apis=None)
```

`FullMatchingClient(config, output_dir, sdk=None, max_http_attempts=400,
max_accounted_tokens=12000000)` is matching-only, accepts exactly `qwen-flash`,
provides a thread-safe shared request/token budget, and binds every request to a
source API. Tests inject an SDK fixture. The root agent owns actual network
requests with the already authorized process environment; no credentials belong
in command arguments or files.

From `D:\graduate\DFrameworkTest\experiments\craft_vs_crossprobe\tensorflow2pytorch\full3_20261117`:

```powershell
D:\anaconda3\envs\tf_env\python.exe -B code\prepare_matchers.py --variant flash210 --output-dir inputs\crossprobe_qwen_auto_flash210 --workers 4 --max-http-attempts 400 --max-accounted-tokens 12000000

D:\anaconda3\envs\tf_env\python.exe -B code\prepare_matchers.py --variant bert210 --output-dir inputs\crossprobe_bert_v3_diagnostic210

D:\anaconda3\envs\tf_env\python.exe -B code\prepare_matchers.py --variant flash210 --output-dir inputs\crossprobe_qwen_auto_flash210 --verify-only

D:\anaconda3\envs\tf_env\python.exe -B -m unittest discover -s tests -p test_full_matchers.py -v
```

Default input paths point to the fixed original inventory/docs/anchors, the
original Flash12 artifact and frozen BERT V3 directory. The CLI requires exactly
210 distinct source APIs, writes only below `full3_20261117`, and returns exit3
for incomplete preparation. It never starts migration. Imported preparation
costs and new requests have separate counts and ledgers; reused paid responses
must not be counted as newly billed model calls.
