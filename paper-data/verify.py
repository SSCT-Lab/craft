#!/usr/bin/env python3
"""Verify the curated manuscript data without executing experiments."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import re
import zipfile

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def read_csv(path):
    with (ROOT / path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    # The inventory is exact: a file added without updating the inventory fails.
    checksums = {}
    for line in (ROOT / 'CHECKSUMS.sha256').read_text(encoding='utf-8').splitlines():
        expected, path = line.split('  ', 1)
        checksums[path] = expected
        check(digest((ROOT / path).read_bytes()) == expected, f'Hash mismatch: {path}')
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*')
              if p.is_file() and p.name not in {'.git', 'CHECKSUMS.sha256'}
              and '.git' not in p.relative_to(ROOT).parts
              and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    check(actual == set(checksums), f'File inventory mismatch: {actual ^ set(checksums)}')
    for source in read_json('provenance/sources.json'):
        if source['operation'] == 'byte-for-byte copy':
            check(checksums[source['published_path']] == source['source_sha256'],
                  f"Original-byte mismatch: {source['published_path']}")

    paper = read_json('provenance/paper.json')
    check(len(paper['tables']) == 7, 'Expected seven manuscript tables')
    candidate = read_csv('tables/01_candidate_validation.csv')
    total = candidate[-1]
    check((int(total['candidates']), int(total['verified'])) == (37, 30), 'Candidate total')
    for row in candidate:
        c, v = int(row['candidates']), int(row['verified'])
        check(round(100 * (c-v) / c, 1) == float(row['false_alarm_percent']), 'False alarm percentage')
    check(sum(int(x['candidates']) for x in candidate[:-1]) == 37, 'Candidate sum')
    bugs = read_csv('tables/02_bug_summary.csv')
    check([int(x['paper_id']) for x in bugs] == list(range(1, 31)), 'Bug IDs')
    check(Counter(x['status'] for x in bugs) == {'Fixed': 11, 'Confirmed': 11, 'Pending': 8}, 'Bug statuses')
    check(Counter(x['framework'] for x in bugs) == {'paddle': 14, 'tensorflow': 7, 'pytorch': 9}, 'Bug frameworks')

    converters = read_csv('tables/03_traditional_conversion.csv')
    for row in converters:
        check(round(100*(int(row['S_C'])-int(row['S_B']))/int(row['N']), 2) == float(row['gain_pp']), 'Converter gain')
        if row['direction'].startswith('Total'):
            prefix = 'pt' if '(pt)' in row['direction'] else 'tf'
            rows = [x for x in converters if x['direction'].startswith(prefix)]
            check(all(sum(int(x[k]) for x in rows) == int(row[k]) for k in ('N','S_C','S_B')), 'Converter group totals')
    for pair in ('tf2pt', 'tf2pd'):
        row = next(x for x in converters if x['direction'] == pair)
        raw = read_json(f'conversion/{pair}.json')['global_stats']
        check((raw['llm_total_cases'], raw['llm_pt_success' if pair == 'tf2pt' else 'llm_pd_success'], raw['onnx_run_success'])
              == tuple(int(row[k]) for k in ('N','S_C','S_B')), f'Converter evidence: {pair}')

    # Read archives without extracting or running their contents.
    source_ids = {}
    source_members = 0
    for direction, n in [('pytorch2tensorflow', 700), ('tensorflow2pytorch', 805)]:
        base = ROOT / 'sources' / direction
        rows = [json.loads(s) for s in (base / 'cases.jsonl').read_text(encoding='utf-8').splitlines()]
        source_ids[direction] = {x['case_id'] for x in rows}
        check(len(rows) == len(source_ids[direction]) == n, f'Source cohort: {direction}')
        archives = {x['fixture']['archive']: {} for x in rows}
        for row in rows:
            check(row['source_status'] == 'eligible', 'Unexpected source status')
            fixture = row['fixture']
            for name, expected in fixture['sha256'].items():
                archives[fixture['archive']][fixture['prefix'] + name] = expected
        for name, members in archives.items():
            with zipfile.ZipFile(base / name) as archive:
                actual_members = {x.filename for x in archive.infolist() if not x.is_dir()}
                check(actual_members == set(members), f'Unexpected source archive members: {name}')
                for member, expected in members.items():
                    check(digest(archive.read(member)) == expected, f'Source fixture hash: {member}')
                    source_members += 1

    migration = read_csv('tables/04_fixed_source_migration.csv')
    entries = read_json('migration/index.json')
    check(len(entries) == len(migration) == 16, 'Expected 16 migration groups')
    case_count = 0
    for entry in entries:
        key = entry['direction'], entry['method']
        reported = next(x for x in migration if (x['direction'], x['method']) == key)
        rows = read_csv(entry['cases'])
        check(len(rows) == len({r['case_id'] for r in rows}), f'Duplicate cases: {key}')
        check({r['case_id'] for r in rows} == source_ids[entry['direction']], f'Cohort mismatch: {key}')
        check((len(rows), sum(int(r['E']) for r in rows), sum(int(r['P']) for r in rows))
              == tuple(int(reported[k]) for k in ('N','E','P')), f'Migration totals: {key}')
        check(round(100*int(reported['P'])/int(reported['N']), 2) == float(reported['preservation_percent']), f'P/N: {key}')
        for row in rows:
            check(0 <= int(row['P']) <= int(row['E']) <= 1, f'Invalid E/P: {key}')
            if int(row['E']):
                check((row['intent_label'] == 'preserved') == bool(int(row['P'])), f'Label/P mismatch: {key}')
        if entry['method'] in ('DLLens','MirrorFuzz','Gandalf'):
            method = entry['method'].lower()
            reviews = read_json(f'migration/{entry["direction"]}/reviews/{method}.json')
            by_id = {r['review_id']: r for r in reviews}
            executable = [r for r in rows if int(r['E'])]
            check({r['review_id'] for r in executable} == set(by_id), f'Review coverage: {key}')
            for row in executable:
                check(by_id[row['review_id']]['label'] == row['intent_label'], f'Resolved review label: {key}')
        case_count += len(rows)

    target_members = target_programs = 0
    for manifest in (ROOT / 'migration').glob('*/targets/*_manifest.json'):
        rows = json.loads(manifest.read_text(encoding='utf-8'))
        by_archive = {}
        for row in rows:
            check('/attempt_1/' in row['source_path'], f'Unexpected non-first target: {row["source_path"]}')
            by_archive.setdefault(row['archive'], []).append(row)
        for name, members in by_archive.items():
            with zipfile.ZipFile(manifest.parent / name) as archive:
                check(set(archive.namelist()) == {r['member'] for r in members}, f'Target inventory: {name}')
                for row in members:
                    data = archive.read(row['member'])
                    check(len(data) == row['bytes'] and digest(data) == row['sha256'], f'Target evidence hash: {row["member"]}')
                    target_members += 1
        program_ids = {x['case_id'] for x in rows if x['member'].endswith('/target.py')}
        direction = manifest.parent.parent.name
        method = manifest.name.removesuffix('_manifest.json')
        case_rows = read_csv(f'migration/{direction}/{method}.csv')
        check(program_ids == {x['case_id'] for x in case_rows if int(x['E'])}, 'First-target program coverage')
        target_programs += len(program_ids)

    repair = read_csv('tables/06_repair_fuzzing.csv')
    ablation_all = read_csv('tables/07_no_repair_ablation.csv')
    ablation = [x for x in ablation_all if not x['direction'].startswith('Total')]
    for total_row in (x for x in ablation_all if x['direction'].startswith('Total')):
        prefix = re.search(r'\((\w+)\)', total_row['direction']).group(1)
        rows = [x for x in ablation if x['direction'].startswith(prefix)]
        check(all(sum(int(x[k]) for x in rows) == int(total_row[k]) for k in ('N','S_R','S_NR')), 'Ablation group totals')
        check(round(100*(int(total_row['S_R'])-int(total_row['S_NR']))/int(total_row['N']),2) == float(total_row['gain_pp']), 'Ablation group gain')
    count_fields = ['F0','R1','R2','R3','VR1_count','VR2_count','S0','VS1_count','VS2_count','VS3_count']
    total = next(x for x in repair if x['direction'] == 'Total')
    directions = [x for x in repair if x['direction'] != 'Total']
    check(all(sum(int(x[k]) for x in directions) == int(total[k]) for k in count_fields), 'Repair totals')
    for row in repair:
        recovered = sum(int(row[f'R{i}']) for i in range(1,4))
        for i in range(1,4):
            check(round(100*int(row[f'R{i}'])/int(row['F0']),2) == float(row[f'RR{i}_percent']), 'Repair rate')
            check(round(100*int(row[f'VS{i}_count'])/int(row['S0']),2) == float(row[f'VS{i}_percent']), 'Initially successful fuzzing rate')
        for i in range(1,3):
            check(round(100*int(row[f'VR{i}_count'])/recovered,2) == float(row[f'VR{i}_percent']), 'Repaired fuzzing rate')
    def aggregate_repair(folders):
        combined = dict.fromkeys(count_fields,0)
        for folder in folders:
            rs = read_json(folder+'/repair_stats_summary.json')['repair_stats']
            ms = read_json(folder+'/mutate_stats_summary.json')['mutate_stats']
            combined['F0'] += rs['effective_failed_total']
            combined['S0'] += ms['initial_success_total']
            for i in range(1,4):
                combined[f'R{i}'] += rs['repaired_at'][str(i)]
                combined[f'VS{i}_count'] += ms['mutate_success_at'][str(i)]
            for i in range(1,3):combined[f'VR{i}_count'] += rs['post_repair_mutation_success'][str(i)]
        return combined
    for group in read_json('repair/index.json'):
        combined = aggregate_repair(group['summary_directories'])
        if group['component_summary_directories']:
            check(combined == aggregate_repair(group['component_summary_directories']), f'Component batches: {group["direction"]}')
        row = next(x for x in directions if x['direction'] == group['direction'])
        check(all(int(row[k]) == v for k,v in combined.items()), f'Repair evidence: {group["direction"]}')
        ab = next(x for x in ablation if x['direction'] == row['direction'])
        recovered = sum(int(row[f'R{i}']) for i in range(1,4))
        check(int(ab['N']) == int(row['F0']) + int(row['S0']), 'Ablation denominator')
        check(int(ab['S_NR']) == int(row['S0']), 'No-repair successes')
        check(int(ab['S_R']) == int(row['S0']) + recovered, 'Repaired successes')
        check(round(100*recovered/int(ab['N']),2) == float(ab['gain_pp']), 'Repair gain')
    check(tuple(sum(int(r[k]) for r in ablation) for k in ('N','S_NR','S_R')) == (5263,2752,4536), 'Ablation totals')

    cost = read_csv('tables/05_generation_cost.csv')
    selected = read_json('cost/selected_usage.json')
    check(len(cost) == len(selected) == 16, 'Expected 16 cost rows')
    for row in cost:
        source = next(x for x in selected if (x['direction'],x['method']) == (row['direction'],row['method']))
        check((int(row['requests']),int(row['tokens'])) == (source['requests'],source['tokens']), 'Cost summary')
    print(json.dumps({'status':'passed','files':len(checksums),'paper_tables':7,
                      'source_cases':1505,'source_archive_members':source_members,
                      'migration_case_rows':case_count,'selected_target_programs':target_programs,
                      'target_archive_members':target_members,'repair_directions':6,
                      'scope':'Arithmetic, archived-record correspondence, and byte integrity; see provenance/coverage.csv for missing raw evidence.'},indent=2))


if __name__ == '__main__':
    main()
