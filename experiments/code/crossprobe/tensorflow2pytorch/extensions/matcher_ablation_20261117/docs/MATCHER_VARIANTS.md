# Fixed matcher sensitivity variants

This extension changes the CrossProbe API-alignment artifact before migration.
It does not edit the completed experiment, its V4 maps, prompts, source fixtures,
generation client, protocol, or results. It never reads CRAFT counterpart maps or
migration outcomes. No prompt/model/row is selected to obtain a preferred ranking.
The suite runner owns the later paired migrations and independent intent review.

## Predeclared groups and interpretation

| Group | Alignment knowledge | Migration generation | Meaning |
|---|---|---|---|
| `crossprobe_qwen_plus_v4` | Existing frozen Qwen Plus proposals plus 73 independent manual semantic revisions | Existing fixed Qwen Plus configuration | Previously completed practical variant; unchanged |
| `crossprobe_qwen_turbo_auto` | Same frozen V4 candidate retrieval, documents, JSON schema, unified system `PROMPT`, same-name anchor policy and outside-candidate documentation check; Qwen Turbo for the remaining proposals; no post-proposal manual semantic revision | The same fixed Qwen Plus configuration | Automatic practical sensitivity arm |
| `crossprobe_bert_v3_diagnostic` | Exact rows and scores from the previously frozen full-encoder V3 reconstruction, restricted to the same source universe | The same fixed Qwen Plus configuration | Known failed reconstruction, deliberately executable as a diagnostic arm |

The Turbo/V4 comparison changes **both matching model and post-proposal human
revision policy**. It is therefore not a pure model ablation. Frozen V4 reviewed
same-name anchors remain shared upstream knowledge: they are not removed just to
make this group weaker. Anchor-selected APIs make no Turbo request. The manifest
records their count and records zero post-proposal manual corrections.

The BERT group is not the authors' original checkpoint. Its old independent
semantic-quality failure remains attached to the new artifact. Structural
readiness does not conceal or repair it, and semantic failure does not block the
diagnostic migration arm. A poor reconstruction cannot by itself establish that
the original paper's complete method is inferior.

## Fixed model choice and availability

On 2026-11-17, the official [Model Studio pricing page](https://www.alibabacloud.com/help/en/model-studio/model-pricing)
still listed the `qwen-turbo` alias for Beijing and Singapore and said the family
would no longer be updated. The official [historical snapshot retirement notice](https://www.alibabacloud.com/en/notice/model_studio_notice_on_the_decommissioning_of_selected_historical_snapshot_models_730?_p_lc=1)
listed `qwen-turbo-latest`, `qwen-turbo-2025-04-28` and
`qwen-turbo-2024-11-01` for retirement. Accordingly this extension predeclares the
exact alias **`qwen-turbo`**, rather than assuming a retired snapshot is callable.
The root agent must confirm account/region availability through the actual
recorded request. These web documents do not establish account-specific access.
The alias can have weaker version reproducibility than an immutable snapshot;
returned model names, response IDs and raw responses are retained.

There is no fallback to Plus, Flash, another Turbo snapshot, or another provider.
If unavailable, the group records the infrastructure failure rather than choosing
an alternative by observed benchmark performance. Configuration cannot change
the generation model: only the isolated matching client accepts Turbo. It reuses
the original `QwenClient.create`, retry policy, durable ledger, budget counters
and accounting with a separate matching-only constructor and exact allowlist.

## Pipeline, errors and freeze

1. Load the complete predeclared source-API list for the phase. Initially this is
   the fixed 12 pilot APIs. The CLI checks the count; it has no selective API
   omission or per-API prompt switch. A future full group needs its own declared
   list/output directory after the user confirms expansion.
2. Load the same public TF/Torch document corpus and approved same-name anchors.
   Reuse the unchanged V4 `CandidateRetriever`, top12 candidates, `build_messages`
   / `PROMPT`, JSON parser and documentation validation. Hash all dependencies.
3. Keep the same frozen-anchor priority. For all remaining APIs ask Turbo through
   the same V4 `propose` function, including its mandatory actual-doc follow-up
   for selected components outside the retrieved list. The actual API documents
   are retained for CrossProbe distinction; no document deprivation is used.
4. Keep semantic decisions exactly as proposed. The existing lossless
   `countersparts` field-spelling alias is the same parser behavior as V4 and is
   recorded; it does not change counterpart meaning. Other JSON/schema/doc errors
   become terminal `processing_error` dispositions with no published counterpart.
   Raw provider responses and transport errors remain in the durable request
   ledger. No person converts an error into an intentionally incorrect mapping,
   fills a missing operation, or edits a model's semantic choice.
5. Every requested source receives a terminal completed/error disposition. Errors,
   model-unsupported/uncertain APIs and absent frozen-BERT rows stay unmapped for
   screening and remain in the common migration denominator. They do not vanish
   from N. A terminal processing error is not a claim that the mathematical
   operation is impossible in PyTorch.
6. Freeze CSV, source dispositions, full proposal records, actual request ledgers,
   and all hashes before any target test is generated. A frozen output directory
   cannot be overwritten/repaid by `--resume`; `verify_variant` checks it instead.
   Resume is only for interrupted, unfrozen preparation and reuses completed and
   error decisions without making another semantic attempt. Transport retries
   are the predeclared infrastructure policy, not outcome-guided retries.

`structural_ready` means all source dispositions are present and the file/hash
lineage is valid. It is not semantic correctness, executable migration success,
or preserved intent. Automatic-map mistakes are measured by the downstream
frozen paired test rather than silently corrected. The BERT diagnostic similarly
checks its original CSV, metadata, training manifest, real checkpoint files and
source quality-review bindings while preserving `semantic_quality_passed=false`.

## Artifacts and Python API

`build_turbo_alignment(apis, docs_path, anchors_path, output_dir, client=None,
model="qwen-turbo", *, workers=4, resume=False, dry_run=False, retriever=None)`
returns the frozen `variant_manifest.json` dictionary. `client` follows the
OpenAI-compatible `client.chat.completions.create` interface. Tests inject a fake
client; only the root agent performs paid requests.

`freeze_bert_v3_diagnostic(apis, frozen_mapping_dir, output_dir, docs_path,
*, training_manifest_path=None)` subsets the old CSV with unchanged target APIs,
scores and source/target docs. It does not retrain, recalibrate or select rows by
new outcomes. Every listed source has a mapped/unmapped disposition.

`verify_variant(output_dir, expected_apis=None)` validates the declared source
universe, file hashes and CSV/meta/matching-manifest lineage, independently of
semantic quality. Both builders and the CLI restrict writes to this extension.

| File | Purpose |
|---|---|
| `mapping.csv`, `mapping.meta.json` | Old CrossProbe adapter-compatible mapping and lineage |
| `mapping_records.json` (Turbo) | V4 adapter-compatible conditions, differences and compositions |
| `support.json` | Every requested source API, including processing failures/unmapped APIs |
| `decisions/*.json`, `requests/<run>/*.json` (Turbo) | Per-API cache and unmodified sanitized durable provider ledger |
| `matching_manifest.json` (Turbo) | Frozen V4-style preparation inputs, outputs and request hashes |
| `input_basis.json` | Input/code/model/source-universe provenance |
| `source_quality_review.json` (BERT) | Preserved old failed independent review |
| `variant_manifest.json` | Structural readiness, diagnostic labels, adapter kind and all artifact hashes |

The outer `variant_manifest.json` hashes the actual `matching_manifest.json` and
`mapping.meta.json`, avoiding circular self-hashes. BERT additionally records and
checks the old frozen source-artifact and actual checkpoint hashes. Its weights
are referenced in place, not duplicated. Outputs under the original experiment
or outside this extension are rejected.

## Commands

Run from the extension root
`D:\graduate\DFrameworkTest\experiments\craft_vs_crossprobe\tensorflow2pytorch\extensions\matcher_ablation_20261117`.
The predeclared API-list file below is the existing 12-name pilot list. The old
config supplies the endpoint and key **environment variable name**, never a key
literal. The matching model override applies only to these preparation requests.

```powershell
D:\anaconda3\envs\tf_env\python.exe -B code\matcher_variants.py --variant crossprobe_qwen_turbo_auto --pilot-apis ..\..\results\alignment_v4\pilot_api_names.json --docs ..\..\data\crossprobe_public_docs_v2.json --anchors ..\..\data\anchor_reviewed_v2.json --config ..\..\configs\protocol.json --output-dir inputs\crossprobe_qwen_turbo_auto --workers 4 --max-http-attempts 48 --max-accounted-tokens 1500000

D:\anaconda3\envs\tf_env\python.exe -B code\matcher_variants.py --variant crossprobe_bert_v3_diagnostic --pilot-apis ..\..\results\alignment_v4\pilot_api_names.json --docs ..\..\data\crossprobe_public_docs_v2.json --output-dir inputs\crossprobe_bert_v3_diagnostic

D:\anaconda3\envs\tf_env\python.exe -B code\matcher_variants.py --variant crossprobe_qwen_turbo_auto --pilot-apis ..\..\results\alignment_v4\pilot_api_names.json --docs ..\..\data\crossprobe_public_docs_v2.json --output-dir inputs\crossprobe_qwen_turbo_auto --verify-only

D:\anaconda3\envs\tf_env\python.exe -B -m unittest discover -s tests -p test_matcher_variants.py -v
```

The default `--expected-source-count 12` guards the pilot scope. There is no
automatic 210-API expansion and no full migration command in this module. The
suite runner must keep migration generation Qwen Plus, source cases, executors,
budgets, intent criteria and denominators fixed across its four groups. Mapping
preparation costs belong to a separate ledger category from migration requests.
# 当前实际选型修订

2026-11-17：初次 qwen-turbo 请求及探针均为 429 limit_requests，没有模型输出，相关文件留在 inputs/crossprobe_qwen_turbo_auto，不得计为低匹配效果。用户随后允许换用可用模型；下一候选 qwen-flash 探针成功，已按同一自动提示和文档完成 inputs/crossprobe_qwen_auto_flash：12 个决定、12 个映射、0 个处理错误。实际模型为 qwen-flash，逻辑组 ID 为 crossprobe_qwen_auto；匹配客户端精确允许 qwen-turbo/qwen-flash，迁移客户端仍仅允许 Qwen Plus。下文原 Turbo 设计保留为历史方案，实际运行以本修订、suite.json 和已冻结的新 manifest 为准。

