"""Reconcile every publication against the pre-adjudication Git snapshot."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = 'db46fef457327bb7a7cfaec6b9c3004b22b7fc35'


def old(path):
    return subprocess.check_output(['git', 'show', f'{BASE}:{path}'], cwd=ROOT)


def read(path):
    return json.loads((ROOT / path).read_text())


def verify():
    decisions = read(HERE.relative_to(ROOT) / 'adjudications.json')['programs']
    selected = {r['review_id']: r for r in decisions}
    assert len(selected) == 93
    assert [r['no'] for r in decisions if r['label'] == 'preserved'] == [88]
    assert sum('first' in r['stages'] for r in decisions) == 77
    assert sum('final' in r['stages'] for r in decisions) == 91
    checked, changes, stage_rows = 0, [], []
    for direction, n in [('pytorch2tensorflow', 700), ('tensorflow2pytorch', 805)]:
        for method in ['dllens', 'gandalf', 'mirrorfuzz']:
            sub = 'migration_results' if method == 'gandalf' and n == 805 else 'results'
            dest = f'experiments/craft_vs_{method}/{direction}/{sub}'
            previous = json.loads(old(dest + '/intent_review.json'))
            current = read(dest + '/intent_review.json')
            before = {p['review_id']: p for p in previous['programs']}
            after = {p['review_id']: p for p in current['programs']}
            assert before.keys() == after.keys()
            for rid, p in after.items():
                if rid in selected:
                    decision = selected[rid]
                    assert p['previous_review'] == before[rid]
                    assert p['label'] == decision['label']
                    assert p['checklist'] is None
                    assert p['counts_as_preserved'] == (decision['no'] == 88)
                    assert p['material_sha256'] == decision['material_sha256']
                    # No code, fixture, trace, prior reviewers or execution was changed.
                    changed_keys = {k for k in p if p.get(k) != before[rid].get(k)}
                    assert changed_keys <= {'previous_review', 'label', 'review_status', 'counts_as_preserved',
                                            'checklist', 'checklist_source', 'rationale', 'label_source', 'human_adjudication'}
                    checked += 1
                else:
                    assert p == before[rid]
            with (ROOT / dest / 'case_results.csv').open(encoding='utf-8-sig') as stream:
                cases = list(csv.DictReader(stream))
            earlier = list(csv.DictReader(io.StringIO(old(dest + '/case_results.csv').decode('utf-8-sig'))))
            assert len(cases) == len(earlier) == n
            for a, b in zip(earlier, cases):
                assert a['case_id'] == b['case_id']
                diff = {k for k in a if a[k] != b[k]}
                assert diff <= {'P', 'P_first', 'intent_label', 'intent_label_first'}
                for stage, suffix in [('final', ''), ('first', '_first')]:
                    if a['P' + suffix] != b['P' + suffix]:
                        changes.append((direction, method, stage, a['case_id'], int(b['P' + suffix]) - int(a['P' + suffix])))
            summary = read(dest + '/summary.json')
            previous_summary = json.loads(old(dest + '/summary.json'))
            allowed = {'P', 'P_first', 'P_over_N', 'P_over_S', 'intent_review_stages', 'intent_review_kind', 'human_adjudication'}
            assert {k for k in summary if summary.get(k) != previous_summary.get(k)} <= allowed
            for stage, v in summary['intent_review_stages'].items():
                suffix = '_first' if stage == 'first' else ''
                assert sum(int(r['S' + suffix]) for r in cases) == v['S']
                assert sum(int(r['P' + suffix]) for r in cases) == v['P']
                assert sum(r['intent_label' + suffix] == 'uncertain' for r in cases) == 0
                assert v['labels'].get('uncertain', 0) == 0
                assert v['P'] + v['labels'].get('changed', 0) == v['S']
                stage_rows.append({'direction': direction, 'method': method, 'stage': stage, 'S': v['S'], 'P': v['P'], 'U': 0})
            proof = read(dest + '/verification.json')
            for name in ['summary.json', 'case_results.csv', 'intent_review.json']:
                assert hashlib.sha256((ROOT / dest / name).read_bytes()).hexdigest() == proof['files_sha256'][name]
    assert checked == 93
    assert changes == [('pytorch2tensorflow', 'mirrorfuzz', 'final', 'pttf-2b060a98c4450bfa', 1)]
    for cohort in ['fixed700', 'fixed805']:
        path = f'baselines/reports/{cohort}/comparison.json'
        current = read(path)['rows']
        prior = json.loads(old(path))['rows']
        historical = lambda rows: [r for r in rows if not any(r['method'].startswith(m + '_') for m in ['dllens', 'gandalf', 'mirrorfuzz'])]
        for a, b in zip(historical(prior), historical(current)):
            if cohort == 'fixed805' and a['method'] in {'craft_merged', 'craft_mapping_completed', 'crossprobe_flash'}:
                assert b['P'] == a['P'] + 1 and b['uncertain'] == 0
                assert b['P_over_N'] == b['P'] / b['N'] and b['P_over_S'] == b['P'] / b['S']
                ignore = {'P', 'P_over_N', 'P_over_S', 'P_source', 'uncertain', 'provenance', 'source_sha256'}
            else:
                ignore = {'source_sha256'} if cohort == 'fixed805' else set()
            assert {k: v for k, v in a.items() if k not in ignore} == {k: v for k, v in b.items() if k not in ignore}
    supplemental = read(HERE.relative_to(ROOT) / 'historical_adjudications.json')
    historical_rows_verified = 0
    for publication in supplemental['publications']:
        dest = publication['directory']
        earlier = list(csv.DictReader(io.StringIO(old(dest + '/case_results.csv').decode('utf-8-sig'))))
        with (ROOT / dest / 'case_results.csv').open() as stream:
            current = list(csv.DictReader(stream))
        for a, b in zip(earlier, current):
            if a != b:
                assert a['case_id'] == 'tfpt-5e21b26016dfb6ac'
                assert a['method'] in {'craft_merged', 'craft_mapping_completed', 'crossprobe_flash'}
                assert b == {**a, 'P': '1', 'intent_label': 'preserved'}
                historical_rows_verified += 1
        summary = read(dest + '/summary.json')
        for method, values in summary['methods'].items():
            selected_rows = [r for r in current if r['method'] == method]
            assert len(selected_rows) == values['N']
            for flag in ['S', 'P']:
                assert sum(int(r[flag]) for r in selected_rows) == values[flag]
    assert historical_rows_verified == 7  # CRAFT is copied into three comparison publications.
    combined = 'baselines/reports/directional_comparison/comparison.json'
    assert read(combined)['known_usage_lower_bound'] == json.loads(old(combined))['known_usage_lower_bound']
    export = read(HERE.relative_to(ROOT) / 'paper_data.json')
    for path, sha in export['source_sha256'].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha
    result = {'base_commit': BASE, 'human_programs_verified': checked, 'preserved': 1, 'changed': 92,
              'uncertain': 0, 'P_changes': changes, 'stages': stage_rows,
              'additional_human_programs_verified': 2, 'duplicated_historical_rows_verified': historical_rows_verified,
              'other_program_labels_unchanged': True, 'only_authorized_CRAFT_and_Flash_labels_changed': True,
              'S_fixtures_generation_and_costs_unchanged': True, 'source_hashes_verified': len(export['source_sha256'])}
    (HERE / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'stages'}, ensure_ascii=False))


if __name__ == '__main__':
    verify()
