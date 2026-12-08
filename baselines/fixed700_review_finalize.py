"""Validate two independent reviews, adjudicate explicitly, and publish agent P."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load
from experiments.code.shared.intent import finalize_audits
from .fixed700 import ROOT


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def review_digest(review):
    return hashlib.sha256(json.dumps(review, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def apply_supplements(items, supplements):
    """Keep both versions when a reviewer independently corrects their own record."""
    indexed = {r['review_id']: r for r in items}
    if len(indexed) != len(items): raise ValueError('Duplicate original review')
    revised = set()
    for supplement in supplements:
        updated = ({**supplement['review'],
                    'revision_reason': supplement.get('revision_reason'),
                    'supersedes_review_sha256': supplement.get('supersedes_review_sha256')}
                   if 'review' in supplement else supplement)
        key = updated['review_id']
        original = indexed.get(key)
        if original is None or key in revised:
            raise ValueError('Unknown or duplicate review supplement')
        if (updated.get('reviewer') != original['reviewer'] or
                updated.get('reviewer_kind') != original['reviewer_kind'] or
                updated.get('supersedes_review_sha256') != review_digest(original) or
                not updated.get('revision_reason', '').strip()):
            raise ValueError('Review supplement lacks a verified predecessor and reason')
        indexed[key] = {**updated, 'superseded_review': original}
        revised.add(key)
    return list(indexed.values())


def collect(directory):
    manifest = load(directory / 'manifest.json')
    entries = manifest['cases']
    reviews = []
    sources = {}
    for reviewer in ['reviewer_A', 'reviewer_B']:
        path = directory / (reviewer + '.jsonl')
        items = read_lines(path)
        if any(r['reviewer'] != reviewer or r['reviewer_kind'] != 'independent_agent' for r in items):
            raise ValueError('Review identity does not match its independently assigned file')
        supplement_path = directory / (reviewer + '_supplements.jsonl')
        supplements = read_lines(supplement_path)
        reviews.extend(apply_supplements(items, supplements))
        sources[reviewer] = {'count': len(items), 'sha256': digest(path) if path.exists() else None,
                             'supplements': len(supplements),
                             'supplements_sha256': digest(supplement_path) if supplements else None}
    adjudications_path = directory / 'adjudications.jsonl'
    adjudications = read_lines(adjudications_path)
    hashes = {}
    for entry in entries:
        material_path = Path(entry['material_path'])
        if digest(material_path) != entry['material_sha256']:
            raise ValueError('Changed frozen review material')
        for name, expected in load(material_path)['evidence_sha256'].items():
            if name not in hashes: hashes[name] = digest(Path(name))
            if hashes[name] != expected: raise ValueError('Changed underlying review evidence')
    finalized = finalize_audits([r['audit'] for r in entries], reviews, adjudications=adjudications)
    states = Counter(r['review_status'] for r in finalized)
    labels = Counter(r['label'] for r in finalized if r['review_status'] in {'agreed', 'adjudicated'})
    progress = {'distinct_programs': len(finalized), 'reviewer_kind': 'independent_agent',
                'reviewers': sources, 'review_status_counts': dict(states), 'resolved_label_counts': dict(labels),
                'unresolved': states['pending'] + states['disagreement'],
                'manifest_sha256': digest(directory / 'manifest.json'),
                'protocol_sha256': digest(directory / 'REVIEW_PROTOCOL.md'),
                'adjudications_sha256': digest(adjudications_path) if adjudications else None,
                'not_human_gold_labels': True, 'same_model_family_errors_may_be_correlated': True,
                'reviewer_model_identity': 'Inherited parent model; exact served snapshot not exposed by the agent tool.',
                'review_token_usage_available': False, 'review_cost_included_in_generation_usage': False,
                'strict_blinding': False}
    atomic_json(directory / 'review_progress.json', progress)
    atomic_json(directory / 'finalized_programs.json', finalized)
    atomic_json(directory / 'disagreements.json', [r for r in finalized if r['review_status'] == 'disagreement'])
    return entries, finalized, progress


def publish(directory, entries, finalized, progress):
    if progress['unresolved']:
        raise ValueError('Do not publish complete P while independent reviews/adjudications are pending')
    by_id = {r['review_id']: r for r in finalized}
    by_method = {}
    for entry in entries:
        for stage in entry['stages']:
            key = (entry['case_id'], stage)
            indexed = by_method.setdefault(entry['method'], {})
            if key in indexed: raise ValueError('Duplicate source/stage program')
            indexed[key] = by_id[entry['review_id']]
    prepared = []
    for method in ['dllens', 'gandalf', 'mirrorfuzz']:
        dest = ROOT / f'experiments/craft_vs_{method}/pytorch2tensorflow/results'
        summary = load(dest / 'summary.json')
        if summary['completed'] != 700: raise ValueError('Partial generation campaign')
        with (dest / 'case_results.csv').open(encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            fields, records = list(reader.fieldnames), list(reader)
        indexed = by_method[method]
        expected = {(r['case_id'], 'final') for r in records if int(r['S'])}
        if method != 'gandalf':
            expected |= {(r['case_id'], 'first') for r in records if int(r['S_first'])}
        if set(indexed) != expected:
            raise ValueError('Audit material does not cover exactly all executable stage targets')
        prepared.append((method, dest, summary, records, fields, indexed))
    # Validate all three campaigns before changing any published result.
    for method, dest, summary, records, fields, indexed in prepared:
        for name in ['P_first', 'intent_label', 'intent_label_first', 'review_id', 'review_id_first']:
            if name not in fields: fields.append(name)
        for row in records:
            for stage, suffix in [('final', ''), ('first', '_first')]:
                audit = indexed.get((row['case_id'], 'final' if method == 'gandalf' else stage))
                row['P' + suffix] = int(bool(audit and audit['counts_as_preserved']))
                row['intent_label' + suffix] = audit['label'] if audit else 'not_required_execution_failed'
                row['review_id' + suffix] = audit['review_id'] if audit else ''
        final_count, first_count = sum(r['P'] for r in records), sum(r['P_first'] for r in records)
        summaries = {}
        for stage in (['final'] if method == 'gandalf' else ['first', 'final']):
            selected = [r for (case_id, which), r in indexed.items() if which == stage]
            count = sum(r['counts_as_preserved'] for r in selected)
            summaries[stage] = {'S': len(selected), 'P': count, 'P_over_N': count / 700,
                                'P_over_S': count / len(selected) if selected else None,
                                'labels': dict(Counter(r['label'] for r in selected)),
                                'review_status': dict(Counter(r['review_status'] for r in selected))}
        summary.update(P=final_count, P_first=first_count, P_over_N=final_count / 700,
                       P_over_S=final_count / summary['S'] if summary['S'] else None,
                       intent_reviews_pending=0, intent_review_complete=True,
                       intent_review_kind='independent_agent', intent_review_stages=summaries,
                       unknown_intent_is_not_counted_as_preserved=True,
                       historical_P_reaudited_under_this_protocol=False)
        if method == 'dllens':
            allowed = load(ROOT / 'baselines/reports/fixed700/source_scope_audit.json')['case_eligibility']
            summary['official_discovery_scope_projection'].update(
                P=sum(r['P'] for r in records if allowed[r['case_id']]),
                P_first=sum(r['P_first'] for r in records if allowed[r['case_id']]))
        atomic_json(dest / 'summary.json', summary)
        with (dest / 'case_results.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(records)
        method_entries = [r for r in entries if r['method'] == method]
        result = {'provenance': progress, 'stage_metrics': summaries,
                  'programs': [{'stages': e['stages'], 'material_sha256': e['material_sha256'],
                                **by_id[e['review_id']]} for e in method_entries]}
        atomic_json(dest / 'intent_review.json', result)
        proof = load(dest / 'verification.json')
        proof.update(P_pending=False, intent_review_kind='independent_agent',
                     review_protocol_sha256=progress['protocol_sha256'])
        for name in ['summary.json', 'case_results.csv', 'intent_review.json']:
            proof['files_sha256'][name] = digest(dest / name)
        atomic_json(dest / 'verification.json', proof)
        readme = dest / 'README.md'
        text = readme.read_text().replace('P 未完成两份独立审核，保持 null。',
                                         'P 的独立 agent 审核结果见 [审核说明](INTENT_REVIEW.md)。')
        readme.write_text(text)
        lines = [f'# {method} 独立 agent 语义审核', '',
                 '两位独立审查 agent 分别读取同一源/目标证据；结果不是人工金标准。审核输入与输出均保存哈希。', '',
                 '| 阶段 | S | P | P/N | P/S | changed | uncertain |',
                 '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for stage, data in summaries.items():
            conditional = f'{data["P_over_S"]:.2%}' if data['P_over_S'] is not None else '—'
            lines.append(f'| {stage} | {data["S"]} | {data["P"]} | {data["P_over_N"]:.2%} | {conditional} | '
                         f'{data["labels"].get("changed",0)} | {data["labels"].get("uncertain",0)} |')
        lines += ['', 'uncertain 表示证据不足，不计入 preserved，也不应解释为已经证明 changed。'
                  '首轮和反馈后不同程序分别审核；同一程序复用同一审核证据。', '',
                  '`intent_review.json` 包含逐程序的两份判断、必要裁决及证据路径；'
                  '原始生成活动和 raw summary 未改写。旧 audits.json/review_template.csv 是生成阶段材料，最终标签以 intent_review.json 为准。', '',
                  '两位 agent 属于相同模型体系，错误可能相关；路径可能暴露方法，没有宣称严格盲审。'
                  '历史 CRAFT 等 P 未按本轮重新审核，不能将混合来源的 P 当作同一人工金标准或直接用于严格优劣排名。', '']
        (dest / 'INTENT_REVIEW.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'baselines/reports/fixed700/intent_reviews')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if (args.apply and args.directory.resolve() == ROOT / 'baselines/reports/fixed700/intent_reviews'
            and (ROOT / 'baselines/reports/output_policy_20261209/manifest.json').exists()):
        from .output_policy_review import publish as publish_current
        print(json.dumps(publish_current()))
        return
    directory = args.directory.resolve()
    entries, finalized, progress = collect(directory)
    if args.apply: publish(directory, entries, finalized, progress)
    print(json.dumps({k: progress[k] for k in ['distinct_programs', 'review_status_counts', 'unresolved']}))


if __name__ == '__main__': main()
