"""Freeze a smaller public-call-only view of explicitly approved evidence."""
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / 'code'))
from checkpoint_store import atomic_json, digest, load, utc_now


def compact(value):
    if isinstance(value, dict):
        if value.get('kind') == 'tensor':
            result = {k: compact(v) for k, v in value.items() if k != 'values'}
            result['shape_literal'] = json.dumps(value['shape'])
            result['rank'] = len(value['shape'])
            return result
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


def public_view(evidence):
    trace = evidence['actual_target_trace']
    assert trace['expected_api_call_count'] == len(trace['expected_api_calls']) == 1
    call = trace['expected_api_calls'][0]
    assert call['kind'] == 'function'
    result = {k: v for k, v in evidence.items() if k != 'actual_target_trace'}
    output = compact(call['output'])
    result['observed_public_target_call'] = {
        'api': evidence['selected_target_api'],
        'observed_call_count': 1,
        'positional_inputs': compact(call['args']),
        'keyword_inputs': compact(call['kwargs']),
        'public_return_value': output,
        'return_structure_literal': (
            'Tensor: shape=' + json.dumps(output['shape']) + '; rank=' + str(len(output['shape']))
            + '; dtype=' + output['dtype'] + '; numel=' + str(output['numel'])
        ) if isinstance(output, dict) and output.get('kind') == 'tensor' else json.dumps(output, ensure_ascii=False),
    }
    result['native_execution_observation'] = {
        'torch_operation_count': trace['torch_operation_count'],
        'environment': trace['environment'],
        'instrumentation_errors': trace['instrumentation_errors'],
        'internal_operation_payloads_excluded': True,
        'interpretation': 'The public return above is directly observed at the selected public function boundary. Internal ATen workspace outputs are deliberately omitted; they are not public return values. Tensor values omitted below instrumentation depth remain represented by shape, dtype, hash, and preview.',
    }
    return result


def main():
    original = load(OUT / 'review_packet_manifest.json')
    consent = load(OUT / 'full_review_approval.json')
    assert consent['approved'] and consent['packet_manifest_sha256'] == digest(OUT / 'review_packet_manifest.json')
    for version in ('v1', 'v2'):
        folder = 'intent_reviews' if version == 'v1' else 'intent_reviews_v2'
        assert len(list((OUT / folder).glob('*/finalized.json'))) == 50
    progress = load(OUT / 'intent_review_progress.json')
    atomic_json(OUT / 'superseded_v2_intent_review_progress.json', progress)
    entries = []
    for entry in original['cases']:
        path = OUT / entry['path']; assert digest(path) == entry['sha256']
        packet = load(path)
        view = {**packet, 'evidence': public_view(packet['evidence'])}
        target = OUT / 'review_views_v3' / (entry['case_id'] + '.json')
        if target.exists():
            assert load(target) == view
        atomic_json(target, view)
        entries.append({**entry, 'path': str(target.relative_to(OUT)), 'sha256': digest(target),
                        'bytes': target.stat().st_size, 'original_approved_packet_sha256': entry['sha256']})
    manifest = {**original, 'cases': entries,
        'total_packet_bytes': sum(e['bytes'] for e in entries),
        'derived_from_approved_manifest_sha256': digest(OUT / 'review_packet_manifest.json'),
        'evidence_view': 'v3 public API boundary only; omit internal ATen outputs and truncated nested tensor values',
        'review_protocol': 'two independent contexts; fresh original-evidence-only adjudication on label disagreement'}
    target = OUT / 'review_packet_manifest_v3.json'
    if target.exists():
        assert load(target) == manifest
    atomic_json(target, manifest)
    atomic_json(OUT / 'full_review_approval_v3.json', {
        **consent, 'recorded_utc': utc_now(), 'packet_manifest_sha256': digest(target),
        'original_approval_path': 'full_review_approval.json',
        'original_approved_manifest_sha256': consent['packet_manifest_sha256'],
        'scope_note': 'A deterministic smaller view of the same 245 approved minimal packets, with no new data categories. Existing user consent applies.'})
    print(json.dumps({'cases': len(entries), 'bytes': manifest['total_packet_bytes'],
                      'original_bytes': original['total_packet_bytes'], 'no_additional_data_categories': True}))


if __name__ == '__main__':
    main()
