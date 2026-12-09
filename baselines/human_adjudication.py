"""Apply the user's numbered final judgments without inventing checklist evidence.

This is a separate human override layer, not an independent-agent review. Original
checklists and reasons remain intact in previous_review. Reapplying is idempotent.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'baselines/reports/human_adjudication_20261210'
IDENTITY = 'human_uncertain_20261210'


def record_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def apply_historical():
    """Apply two separately identified user decisions to duplicated historical rows."""
    path = DIRECTORY / 'historical_adjudications.json'
    if not path.exists():
        return None
    manifest = load(path)
    programs = manifest['programs']
    if {p['review_id'] for p in programs} != {'8c4a7bf685a83f8157bc3c4f', '591d10373508a8545ba62b9f'} or len(programs) != 2:
        raise ValueError('Supplement must identify exactly the two attached target programs')
    for p in programs:
        if (p['label'] != 'preserved' or p['checklist'] is not None or p['reviewer_kind'] != 'human' or
                digest(ROOT / p['original_material']) != p['original_material_sha256']):
            raise ValueError('Changed supplemental human decision or source material')
    provenance = {k: v for k, v in manifest.items() if k not in {'programs', 'publications'}}
    provenance.update(source=path.relative_to(ROOT).as_posix(), source_sha256=digest(path),
                      distinct_programs=2, dimension_checklist_provided=False)
    prepared = []
    for publication in manifest['publications']:
        dest = ROOT / publication['directory']
        with (dest / 'case_results.csv').open(encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            fields, rows = list(reader.fieldnames), list(reader)
        previous = {(r['method'], r['case_id']): r for r in publication['selected_rows_before']}
        restored, effective, seen = [], [], set()
        for row in rows:
            key = row['method'], row['case_id']
            if key in previous:
                updated = {**previous[key], 'P': '1', 'intent_label': 'preserved'}
                if row not in [previous[key], updated]:
                    raise ValueError('Historical case changed beyond the authorized label')
                restored.append(previous[key]); effective.append(updated); seen.add(key)
            else:
                restored.append(row); effective.append(row)
        if seen != previous.keys() or record_digest(restored) != publication['case_rows_digest_before']:
            raise ValueError('Historical cohort or unrelated case changed')
        summary = deepcopy(publication['summary_before'])
        for method in {key[0] for key in previous}:
            values = summary['methods'][method]
            selected = [r for r in effective if r['method'] == method and int(r['S'])]
            count = sum(int(r['P']) for r in selected)
            values.update(P=count, P_over_N=count / values['N'], P_over_S=count / values['S'],
                          intent_labels_among_executable=dict(Counter(r['intent_label'] for r in selected)),
                          human_adjudication=provenance)
        if load(dest / 'summary.json') not in [publication['summary_before'], summary]:
            raise ValueError('Historical summary changed beyond the authorized adjudication')
        prepared.append((dest, fields, effective, summary, publication['selected_rows_before']))
    for dest, fields, rows, summary, previous in prepared:
        with (dest / 'case_results.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
            writer.writeheader(); writer.writerows(rows)
        atomic_json(dest / 'summary.json', summary)
        atomic_json(dest / 'human_adjudication.json', {'provenance': provenance, 'programs': programs,
                                                     'previous_case_rows': previous})
    atomic_json(DIRECTORY / 'historical_review_progress.json', provenance)
    return provenance


def prepare():
    decisions = load(DIRECTORY / 'adjudications.json')
    index = load(DIRECTORY / 'numbered_index.json')
    rows = decisions['programs']
    if (decisions['adjudication_id'] != IDENTITY or len(rows) != 93 or
            [r['no'] for r in rows] != list(range(1, 94)) or
            len({r['review_id'] for r in rows}) != 93 or
            digest(DIRECTORY / 'numbered_index.json') != decisions['index_sha256'] or
            [{k: r[k] for k in e} for r, e in zip(rows, index)] != index):
        raise ValueError('Human judgments must match the frozen 93-program numbered index')
    if any(r['label'] != ('preserved' if r['no'] == 88 else 'changed') or
           r['reviewer_kind'] != 'human' or r['checklist'] is not None for r in rows):
        raise ValueError('Human judgments differ from the explicit user statement')
    publications = {}
    for row in rows:
        path = ROOT / row['publication_directory']
        document = publications.setdefault(path, load(path / 'intent_review.json'))
        program = next(p for p in document['programs'] if p['review_id'] == row['review_id'])
        old = program['previous_review'] if 'human_adjudication' in program else program
        if (record_digest(old) != row['previous_review_sha256'] or old['label'] != 'uncertain' or
                old['case_id'] != row['case_id'] or old['stages'] != row['stages'] or
                old['material_sha256'] != row['material_sha256']):
            raise ValueError('The frozen program or predecessor judgment changed')
        original = deepcopy(old)
        program.clear()
        program.update(original)
        program.update(label=row['label'], review_status='adjudicated',
                       counts_as_preserved=row['label'] == 'preserved',
                       checklist=None, checklist_source='not_provided_by_human',
                       rationale=row['rationale'], label_source='human_final_adjudication',
                       previous_review=original,
                       human_adjudication={**row, 'adjudication_id': IDENTITY,
                                           'date': decisions['date'],
                                           'source_statement': decisions['source_statement']})
    return decisions, publications


def apply():
    decisions, publications = prepare()  # Validate every override before any write.
    provenance = {k: v for k, v in decisions.items() if k != 'programs'}
    provenance.update(source=DIRECTORY.relative_to(ROOT).as_posix(),
                      adjudications_sha256=digest(DIRECTORY / 'adjudications.json'),
                      programs=93, preserved=1, changed=92, uncertain=0,
                      final_programs=91, first_only_programs=2,
                      additional_LLM_generation_requests=0)
    changes = []
    for dest, document in publications.items():
        programs = document['programs']
        indexed = {(p['case_id'], stage): p for p in programs for stage in p['stages']}
        summary = load(dest / 'summary.json')
        stages = deepcopy(summary['intent_review_stages'])
        for stage, values in stages.items():
            selected = [p for p in programs if stage in p['stages']]
            assert len(selected) == values['S']
            count = sum(p['counts_as_preserved'] for p in selected)
            values.update(P=count, P_over_N=count / summary['N'],
                          P_over_S=count / values['S'] if values['S'] else None,
                          labels=dict(Counter(p['label'] for p in selected)),
                          review_status=dict(Counter(p['review_status'] for p in selected)))
        with (dest / 'case_results.csv').open(encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            fields, cases = list(reader.fieldnames), list(reader)
        for case in cases:
            for stage, suffix in [('first', '_first'), ('final', '')]:
                if (case['case_id'], stage) in indexed:
                    program = indexed[(case['case_id'], stage)]
                    case['P' + suffix] = int(program['counts_as_preserved'])
                    case['intent_label' + suffix] = program['label']
        summary.update(P=stages['final']['P'], P_first=stages['first']['P'],
                       P_over_N=stages['final']['P_over_N'], P_over_S=stages['final']['P_over_S'],
                       intent_review_stages=stages,
                       intent_review_kind='independent_agent_with_human_adjudication',
                       human_adjudication=provenance)
        if 'official_discovery_scope_projection' in summary:
            cohort = 'fixed700' if summary['N'] == 700 else 'fixed805'
            allowed = load(ROOT / f'baselines/reports/{cohort}/source_scope_audit.json')['case_eligibility']
            summary['official_discovery_scope_projection'].update(
                P=sum(int(r['P']) for r in cases if allowed[r['case_id']]),
                P_first=sum(int(r['P_first']) for r in cases if allowed[r['case_id']]))
        document['stage_metrics'] = stages
        document['provenance']['human_adjudication'] = provenance
        document['provenance']['effective_method_review_status_counts'] = dict(Counter(p['review_status'] for p in programs))
        document['provenance']['effective_method_label_counts'] = dict(Counter(p['label'] for p in programs))
        atomic_json(dest / 'intent_review.json', document)
        atomic_json(dest / 'summary.json', summary)
        with (dest / 'case_results.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(cases)
        proof = load(dest / 'verification.json')
        proof.update(intent_review_kind=summary['intent_review_kind'], human_adjudication=provenance)
        for name in ['summary.json', 'case_results.csv', 'intent_review.json']:
            proof['files_sha256'][name] = digest(dest / name)
        atomic_json(dest / 'verification.json', proof)
        lines = ['# 意图审核与人工最终裁决', '',
                 '原两位独立 agent 的逐项判断保留在 previous_review。本轮按用户 2026-12-10 的最终人工判断覆盖待审程序：第 88 例 preserved，其余 changed。'
                 '用户未提供逐项检查或技术理由，因此 human_adjudication.checklist 为 null，不伪造 pass/fail。', '',
                 '| 阶段 | S | P | P/N | P/S | changed | uncertain |',
                 '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for stage, v in stages.items():
            lines.append(f'| {stage} | {v["S"]} | {v["P"]} | {v["P_over_N"]:.2%} | {v["P_over_S"]:.2%} | '
                         f'{v["labels"].get("changed", 0)} | {v["labels"].get("uncertain", 0)} |')
        lines += ['', '[完整编号、人工声明与数据来源](../../../../baselines/reports/human_adjudication_20261210/README.md)。'
                  '此裁决为单人整体判断，不等同于新增两份独立逐项审核；历史 CRAFT P 未重新审核。'
                  '生成程序、执行成功 S、预算及 token 台账不变。', '']
        (dest / 'INTENT_REVIEW.md').write_text('\n'.join(lines))
        for p in programs:
            if 'human_adjudication' in p:
                changes.append({**p['human_adjudication'], 'previous_label': p['previous_review']['label'],
                                'P_delta_per_stage': int(p['counts_as_preserved'])})
    changes.sort(key=lambda r: r['no'])
    atomic_json(DIRECTORY / 'changes.json', changes)
    atomic_json(DIRECTORY / 'review_progress.json', provenance)
    apply_historical()
    return provenance


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.apply:
        print(json.dumps(apply(), ensure_ascii=False))
    else:
        decisions, publications = prepare()
        print(json.dumps({'validated_programs': len(decisions['programs']), 'publications': len(publications)}))
