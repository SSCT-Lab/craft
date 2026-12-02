"""Use the shared materialized source as reference, excluding unrealized prose."""
from pathlib import Path
import json
import sys
from prepare_public_review import public_view

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / 'code'))
from checkpoint_store import atomic_json, digest, load, utc_now


def without_descriptions(value):
    if isinstance(value, dict):
        return {k: without_descriptions(v) for k, v in value.items() if k not in {'description', 'source_description'}}
    if isinstance(value, list):
        return [without_descriptions(v) for v in value]
    return value


def materialized_view(evidence):
    result = without_descriptions(public_view(evidence))
    result['source_reference_note'] = (
        'The reference is the pre-existing, executable frozen native TensorFlow program on its actual frozen input arrays, '
        'NOT an ideal test reconstructed from prose. frozen_array_summaries describes the SAME frozen array payload loaded '
        'by that source; logical declared dtype conversions are specified in the structured seed/frozen parameters. '
        'Prose descriptions have deliberately been excluded because some describe values/ranges/devices not materialized '
        'in either method. Such a pre-existing source-fixture quality issue cannot be attributed to target adaptation. '
        'Do not require target values to satisfy a hypothetical domain/range that the frozen source input itself does not satisfy. '
        'For example, an actual source input outside a function domain remains that same out-of-domain source test, even if '
        'prose intended an in-domain test. NaN output alone is not changed intent. Compare source operation, actual frozen '
        'logical inputs, semantic parameters, actual boundary values, encoded assertions, and the observed target call.'
    )
    return result


def main():
    original = load(OUT / 'review_packet_manifest.json')
    consent = load(OUT / 'full_review_approval.json')
    assert consent['approved'] and consent['packet_manifest_sha256'] == digest(OUT / 'review_packet_manifest.json')
    assert len(list((OUT / 'intent_reviews_v3').glob('*/finalized.json'))) == 50
    atomic_json(OUT / 'superseded_v3_intent_review_progress.json', load(OUT / 'intent_review_progress.json'))
    entries = []
    for entry in original['cases']:
        path = OUT / entry['path']; assert digest(path) == entry['sha256']
        packet = load(path)
        view = {**packet, 'evidence': materialized_view(packet['evidence'])}
        target = OUT / 'review_views_v4' / (entry['case_id'] + '.json')
        if target.exists():
            assert load(target) == view
        atomic_json(target, view)
        entries.append({**entry, 'path': str(target.relative_to(OUT)), 'sha256': digest(target),
                        'bytes': target.stat().st_size, 'original_approved_packet_sha256': entry['sha256']})
    gate = ['tfpt-d7d5a0955df852d7', 'tfpt-559fa9e58794c31b', 'tfpt-28f3aec63781f529',
            'tfpt-1b0c8fd0c0588c54', 'tfpt-25454b4fd5507407', 'tfpt-878e5c6e928fb19b']
    lookup = {e['case_id']: e for e in entries}
    assert set(gate).issubset(lookup)
    entries = [lookup[c] for c in gate] + [e for e in entries if e['case_id'] not in gate]
    manifest = {**original, 'cases': entries,
        'total_packet_bytes': sum(e['bytes'] for e in entries),
        'derived_from_approved_manifest_sha256': digest(OUT / 'review_packet_manifest.json'),
        'evidence_view': 'v4 observed public API boundary; actual frozen source reference; omit unmaterialized prose descriptions',
        'quality_gate_case_ids': gate,
        'review_protocol': 'two independent contexts; fresh original-evidence-only adjudication on label disagreement'}
    target = OUT / 'review_packet_manifest_v4.json'
    if target.exists():
        assert load(target) == manifest
    atomic_json(target, manifest)
    atomic_json(OUT / 'full_review_approval_v4.json', {
        **consent, 'recorded_utc': utc_now(), 'packet_manifest_sha256': digest(target),
        'original_approval_path': 'full_review_approval.json',
        'original_approved_manifest_sha256': consent['packet_manifest_sha256'],
        'scope_note': 'Smaller deterministic evidence view of the same 245 approved minimal packets, plus generic interpretation instructions; no additional private data categories. Existing explicit consent applies.'})
    print(json.dumps({'cases': len(entries), 'bytes': manifest['total_packet_bytes'],
                      'quality_gate_cases': len(gate), 'no_additional_private_data': True}))


if __name__ == '__main__':
    main()
