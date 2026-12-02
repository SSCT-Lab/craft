"""Verify the recorded full campaign without executing targets or calling models."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from checkpoint_store import Store, atomic_json, digest, load, utc_now
from craft_reuse import metrics
from intent import validate_review
from run_full import fingerprint, method_lock, source_identity, verify_fixtures
from run_experiment import artifact_lock, implementation_lock
from xamt_adapter import render_target
from prepare_materialized_review import materialized_view


def main(require_intent_complete=False):
    campaign = load(OUT / 'campaign.json')
    ids = campaign['case_ids']
    cases = load(ROOT / 'data/eligible_cases.source_only.json')
    by_id = {c['case_id']: c for c in cases}
    mapping = load(ROOT / 'data/xamt_matching.json')['mapping']
    assert len(ids) == len(set(ids)) == 805
    assert ids == [c['case_id'] for c in cases]
    assert method_lock(ROOT) == campaign['method_lock']
    assert implementation_lock() == campaign['implementation_lock']
    assert artifact_lock() == campaign['artifact_lock']
    store = Store(OUT)
    rows = []
    for case in cases:
        verify_fixtures(case)
        row = store.read(case['case_id'], fingerprint(case, mapping.get(case['tf_api'], []), campaign['method_lock']))
        assert row is not None
        rows.append(row)
    first = load(OUT / 'validation/first_batch_terminals.json')
    assert len(first) == 58
    for relative, expected in first.items():
        assert digest(OUT / relative) == expected
    batches = [load(p) for p in sorted((OUT / 'batches').glob('batch_*.json'))]
    assert len(batches) == 17
    assert [cid for batch in batches for cid in batch['case_ids']] == ids
    assert [batch['N'] for batch in batches] == [50] * 16 + [5]
    pilot = Path(campaign['pilot_run'])
    pilot_records = {r['case_id']: r for r in load(pilot / 'records.json')}
    reused = [r for r in rows if r['record'].get('reused_pilot')]
    assert len(reused) == len(pilot_records) == 12
    for row in reused:
        cid = row['case_id']; old = pilot_records[cid]; record = row['record']
        assert not record['native_execution_in_full']
        assert record['reuse_origin']['record_sha256'] == digest(pilot / 'tasks' / cid / 'record.json')
        assert record['execution'] == old.get('execution') if 'execution' in record else 'execution' not in old
        if old.get('execution'):
            choice = mapping[by_id[cid]['tf_api']][0]
            code = render_target(by_id[cid], choice['reference'], choice['canonical_parameter_alignment'])
            assert hashlib.sha256(code.encode()).hexdigest() == old['execution']['code_sha256']
    original_manifest = load(OUT / 'review_packet_manifest.json')
    original_entries = {e['case_id']: e for e in original_manifest['cases']}
    original_approval = load(OUT / 'full_review_approval.json')
    assert original_approval['approved'] and original_approval['packet_manifest_sha256'] == digest(OUT / 'review_packet_manifest.json')
    approval = load(OUT / 'full_review_approval_v4.json')
    manifest = load(OUT / 'review_packet_manifest_v4.json')
    assert approval['approved'] and approval['packet_manifest_sha256'] == digest(OUT / 'review_packet_manifest_v4.json')
    assert manifest['derived_from_approved_manifest_sha256'] == original_approval['packet_manifest_sha256']
    assert len(manifest['cases']) == 245
    protocol = load(OUT / 'full_review_protocol_final.json')
    assert protocol['audit_script_sha256'] == digest(OUT / 'audit_full_final.py')
    assert protocol['view_builder_sha256'] == digest(OUT / 'prepare_materialized_review.py')
    assert protocol['public_view_builder_sha256'] == digest(OUT / 'prepare_public_review.py')
    for patch in protocol.get('transport_patch_history', []):
        assert digest(OUT / patch['before_script_snapshot']) == patch['before_script_sha256']
    secret = re.compile(r'sk-[A-Za-z0-9_-]{16,}')
    drive = re.compile(r'(?<![A-Za-z])[A-Za-z]:[\\/][^\s\"\'<>]*')
    approved = {e['case_id']: e for e in manifest['cases']}
    for entry in approved.values():
        path = OUT / entry['path']; raw = path.read_text(encoding='utf-8')
        assert digest(path) == entry['sha256']
        assert not secret.search(raw) and not drive.search(raw)
        packet = json.loads(raw)
        assert packet['case_id'] == entry['case_id'] and packet['review_id'] == entry['review_id']
        old = original_entries[entry['case_id']]
        assert digest(OUT / old['path']) == old['sha256'] == entry['original_approved_packet_sha256']
        assert packet['evidence'] == materialized_view(load(OUT / old['path'])['evidence'])
    requests = 0; responses = 0; tokens = 0; response_by_id = {}
    for request_path in (OUT / 'intent_reviews_final').glob('*/review_*/attempt_*/request.json'):
        value = load(request_path); body = value['request']; requests += 1
        cid = request_path.parents[2].name
        assert body['model'] == manifest['model']
        assert value['packet_sha256'] == approved[cid]['sha256']
        assert 'Authorization' not in value and 'headers' not in value
        raw = json.dumps(body, ensure_ascii=False)
        assert not secret.search(raw) and not drive.search(raw)
        supplied = json.loads(body['messages'][1]['content'])
        assert supplied['evidence'] == load(OUT / approved[cid]['path'])['evidence']
        response_path = request_path.parent / 'response.json'
        if response_path.exists():
            response = load(response_path); responses += 1
            assert response['model'].startswith('qwen-plus')
            tokens += (response.get('usage') or {}).get('total_tokens', 0)
            response_by_id[response['id']] = response
    for path in (OUT / 'intent_reviews_final').glob('*/review_*/review.json'):
        result = load(path); cid = path.parents[1].name
        assert result['packet_sha256'] == approved[cid]['sha256']
        validate_review(result['review'])
        assert result['review']['review_id'] == approved[cid]['review_id']
        assert len(result['review']['rationale']) <= 1600
        if require_intent_complete:
            selected = response_by_id[result['response_id']]
            parsed = json.loads(selected['choices'][0]['message']['content'])
            assert list(parsed)[0] == 'rationale'
            assert all(parsed[key] == result['review'][key] for key in ['label', 'checklist', 'rationale'])
    audits = load(OUT / 'audits_finalized_final.json')
    audits_by_id = {a['case_id']: a for a in audits}
    records = [r['record'] for r in rows]
    value = metrics(records, audits, ids)
    assert value['S'] == 251
    for row in rows:
        if not row['record']['executable']:
            continue
        cid = row['case_id']; audit = audits_by_id[cid]
        assert audit['review_id'] == row['audit']['review_id']
        if row['record'].get('reused_pilot'):
            assert audit == row['audit']
        else:
            final_path = OUT / 'intent_reviews_final' / cid / 'finalized.json'
            if audit.get('review_status') in {'agreed', 'adjudicated'}:
                final = load(final_path)
                assert final['packet_sha256'] == approved[cid]['sha256']
                assert final['audit'] == audit
    if require_intent_complete:
        assert value['intent_review_complete'] and value['intent_reviews_pending'] == 0
        assert len(list((OUT / 'intent_reviews_final').glob('*/finalized.json'))) == 245
        assert audits == load(OUT / 'audits_finalized.json')
        gate = load(OUT / 'validation/intent_final_format_gate.json')
        for item in gate['reviews']:
            assert digest(OUT / 'intent_reviews_final' / item['case_id'] / 'finalized.json') == item['finalized_sha256']
    external = OUT / 'external_CRAFT_snapshot'
    craft = metrics(load(external / 'records.json'), load(external / 'audits.json'), ids)
    external_cases = {c['case_id']: c for c in load(ROOT.parents[1] / 'craft_vs_crossprobe/tensorflow2pytorch/full3_20261117/data/all_materialized.json')}
    assert all(source_identity(c) == source_identity(external_cases[c['case_id']]) for c in cases)
    assert craft['S'] == 586 and craft['P'] == 524 and craft['intent_review_complete']
    all_version_requests = 0
    for folder in ['intent_reviews', 'intent_reviews_v2', 'intent_reviews_v3', 'intent_reviews_v4', 'intent_reviews_final']:
        for path in (OUT / folder).glob('*/review_*/attempt_*/request.json'):
            body = load(path)['request']; raw = json.dumps(body, ensure_ascii=False)
            assert body['model'] == manifest['model']
            assert not secret.search(raw) and not drive.search(raw)
            all_version_requests += 1
    if require_intent_complete:
        artifact = load(OUT / 'final_artifact_manifest.json')
        for relative, expected in artifact['files'].items():
            assert digest(ROOT / relative) == expected
        assert set(artifact['terminal_hashes']) == set(ids)
        for cid, expected in artifact['terminal_hashes'].items():
            assert digest(OUT / 'tasks' / cid / 'terminal.json') == expected
        assert set(artifact['final_intent_audit_hashes']) == set(approved)
        for cid, expected in artifact['final_intent_audit_hashes'].items():
            assert digest(OUT / 'intent_reviews_final' / cid / 'finalized.json') == expected
        paired = load(OUT / 'paired_case_results.json')
        assert [r['case_id'] for r in paired] == ids
        assert sum(r['xamt_S'] for r in paired) == value['S']
        assert sum(r['xamt_P'] for r in paired) == value['P']
        assert sum(r['CRAFT_S'] for r in paired) == craft['S']
        assert sum(r['CRAFT_P'] for r in paired) == craft['P']
        assert load(OUT / 'intent_request_accounting.json')['total_new_http_attempts'] == all_version_requests
    result = {'verified_utc': utc_now(), 'passed': True, 'intent_complete_required': require_intent_complete,
        'N': len(ids), 'batches': len(batches), 'fixture_files_checked': 4 * len(cases),
        'terminal_evidence_receipts_checked': sum(len(r['receipts']) for r in rows),
        'first_checkpoint_terminals_unchanged': len(first), 'pilot_cases_reused_without_target_rerun': len(reused),
        'method_and_infrastructure_and_artifact_locks_unchanged': True,
        'approved_minimal_packets_verified': len(approved), 'final_http_attempts': requests,
        'final_responses': responses, 'final_known_total_tokens': tokens,
        'all_rounds_outgoing_payloads_checked': all_version_requests,
        'XAMT': {k: v for k, v in value.items() if k != 'preserved_case_ids'},
        'CRAFT_read_only': {k: v for k, v in craft.items() if k != 'preserved_case_ids'},
        'CRAFT_executed': False, 'target_executions_in_verification': 0, 'remote_requests_in_verification': 0}
    atomic_json(OUT / 'validation' / ('final_integrity.json' if require_intent_complete else 'execution_integrity.json'), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-intent-complete', action='store_true')
    main(parser.parse_args().require_intent_complete)
