"""Apply a versioned output-policy review without rewriting original reviews/runs."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib
import json
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load
from experiments.code.shared.intent import finalize_audits

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'baselines/reports/output_policy_20261209'
POLICY = 'craft_observable_output_v2_20261209'


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def collect_revision():
    manifest = load(DIRECTORY / 'manifest.json')
    if manifest['policy_id'] != POLICY or digest(DIRECTORY / 'REVIEW_PROTOCOL.md') != manifest['protocol_sha256']:
        raise ValueError('The policy changed after independent review assignment')
    for name, sha in manifest['base_sources'].items():
        if digest(ROOT / name) != sha:
            raise ValueError('The original review snapshot changed: ' + name)
    entries = manifest['cases']
    ids = {e['review_id'] for e in entries}
    if len(ids) != len(entries):
        raise ValueError('Duplicate revision material')
    evidence = {}
    for e in entries:
        material = Path(e['material_path'])
        if digest(material) != e['material_sha256']:
            raise ValueError('Changed revision material')
        for name, expected in load(material)['evidence_sha256'].items():
            actual = evidence.setdefault(name, digest(Path(name)))
            if actual != expected:
                raise ValueError('Changed original execution evidence: ' + name)
    reviews, sources = [], {}
    for reviewer in ['reviewer_A', 'reviewer_B']:
        path = DIRECTORY / (reviewer + '.jsonl')
        records = lines(path)
        if len(records) != len(ids) or {r['review_id'] for r in records} != ids:
            raise ValueError('Each reviewer must independently cover the exact candidate set')
        if any(r['reviewer'] != reviewer or r['reviewer_kind'] != 'independent_agent' or
               r.get('output_policy_id') != POLICY for r in records):
            raise ValueError('Incorrect reviewer identity or output policy')
        sources[reviewer] = {'count': len(records), 'sha256': digest(path)}
        reviews.extend(records)
    adjudications_path = DIRECTORY / 'adjudications.jsonl'
    adjudications = lines(adjudications_path)
    finalized = finalize_audits([e['audit'] for e in entries], reviews, adjudications=adjudications)
    states = Counter(r['review_status'] for r in finalized)
    progress = {'policy_id': POLICY, 'manifest_sha256': digest(DIRECTORY / 'manifest.json'),
                'protocol_sha256': manifest['protocol_sha256'], 'reviewers': sources,
                'adjudications_sha256': digest(adjudications_path) if adjudications else None,
                'distinct_programs': len(entries), 'review_status_counts': dict(states),
                'unresolved': states['pending'] + states['disagreement'],
                'not_human_gold_labels': True, 'strict_blinding': False,
                'same_model_family_errors_may_be_correlated': True,
                'generation_modified': False, 'additional_LLM_generation_requests': 0,
                'historical_CRAFT_P_reaudited': False}
    if progress['unresolved']:
        atomic_json(DIRECTORY / 'disagreements.json', [r for r in finalized if r['review_status'] == 'disagreement'])
        raise ValueError('Resolve all independent review disagreements before publishing')
    for r in finalized:
        for name in r['evidence_paths']:
            evidence.setdefault(name, digest(Path(name)))
    evidence_file = DIRECTORY / 'evidence_sha256.json'
    if evidence_file.exists() and load(evidence_file) != evidence:
        raise ValueError('Revision evidence differs from its frozen hashes')
    atomic_json(evidence_file, evidence)
    progress['evidence_sha256'] = digest(evidence_file)
    atomic_json(DIRECTORY / 'review_progress.json', progress)
    atomic_json(DIRECTORY / 'finalized_programs.json', finalized)
    return entries, finalized, progress


def overlay(cohort, entries, finalized, progress):
    """Overlay only reviewed programs, retaining each entire predecessor judgment."""
    rev_entries, revisions, provenance = collect_revision()
    revision_index = {r['review_id']: r for r in revisions}
    selected = {e['review_id']: e for e in rev_entries if e['cohort'] == cohort}
    base_index = {e['review_id']: e for e in entries}
    if not set(selected) <= set(base_index):
        raise ValueError('Revision refers to an unknown original program')
    for key, e in selected.items():
        if {k: v for k, v in e.items() if k != 'cohort'} != base_index[key]:
            raise ValueError('Revision changed the source, stages, or original audit')
    effective = []
    for old in finalized:
        key = old['review_id']
        effective.append({**revision_index[key], 'output_policy_id': POLICY,
                          'previous_review': old} if key in selected else old)
    states = Counter(r['review_status'] for r in effective)
    labels = Counter(r['label'] for r in effective if r['review_status'] in {'agreed', 'adjudicated'})
    current_progress = {**progress, 'review_status_counts': dict(states),
                        'resolved_label_counts': dict(labels),
                        'output_policy_revision': {**provenance, 'cohort_programs': len(selected),
                                                   'source': DIRECTORY.relative_to(ROOT).as_posix()}}
    return effective, current_progress


def collect_effective(cohort):
    module = importlib.import_module('baselines.' + cohort + '_review_finalize')
    entries, finalized, progress = module.collect(ROOT / 'baselines/reports' / cohort / 'intent_reviews')
    finalized, progress = overlay(cohort, entries, finalized, progress)
    return entries, finalized, progress


def publish():
    collect_revision()  # Reject an incomplete revision before touching any publication.
    changes = []
    for cohort in ['fixed700', 'fixed805']:
        entries, finalized, progress = collect_effective(cohort)
        module = importlib.import_module('baselines.' + cohort + '_review_finalize')
        module.publish(ROOT / 'baselines/reports' / cohort / 'intent_reviews', entries, finalized, progress)
        direction = 'pytorch2tensorflow' if cohort == 'fixed700' else 'tensorflow2pytorch'
        for method in ['dllens', 'gandalf', 'mirrorfuzz']:
            subdir = 'migration_results' if cohort == 'fixed805' and method == 'gandalf' else 'results'
            dest = ROOT / f'experiments/craft_vs_{method}/{direction}/{subdir}'
            summary = load(dest / 'summary.json')
            summary['output_policy_id'] = POLICY
            summary['output_policy_revision'] = 'baselines/reports/output_policy_20261209'
            atomic_json(dest / 'summary.json', summary)
            proof = load(dest / 'verification.json')
            proof['base_review_protocol_sha256'] = progress['protocol_sha256']
            proof['review_protocol_sha256'] = progress['output_policy_revision']['protocol_sha256']
            proof['output_policy_revision'] = progress['output_policy_revision']
            proof['files_sha256']['summary.json'] = digest(dest / 'summary.json')
            atomic_json(dest / 'verification.json', proof)
            document = dest / 'INTENT_REVIEW.md'
            document.write_text(document.read_text() + '\n当前标签含 [2026-12-09 输出口径复审](../../../../baselines/reports/output_policy_20261209/README.md)。'
                                '原协议、原判断和证据包仍保留；本轮新增判断与旧判断通过 previous_review 关联。\n')
        indexed = {e['review_id']: e for e in entries}
        for r in finalized:
            if 'previous_review' not in r:
                continue
            e, old = indexed[r['review_id']], r['previous_review']
            changes.append({'cohort': cohort, 'method': e['method'], 'case_id': e['case_id'],
                            'review_id': r['review_id'], 'source_api': e['source_api'], 'stages': e['stages'],
                            'previous_label': old['label'], 'label': r['label'],
                            'P_delta_per_stage': int(r['counts_as_preserved']) - int(old['counts_as_preserved']),
                            'rationale': r['rationale'], 'review_status': r['review_status']})
    atomic_json(DIRECTORY / 'changes.json', changes)
    rows = ['# CRAFT 输出口径统一及双方向复审', '',
            '本轮明确实际执行管线的最终观测输出：计入已执行的逆布局恢复，允许有序 list/tuple 包装及形状元数据表示等价；六维语义检查仍需全部通过。'
            '这是公开的本地协议修订，不能声称历史 CRAFT 标签已经统一重审。', '',
            '两位独立 agent 复审 50 份程序，包括 Gandalf TF→PT 17 份和 PT→TF 15 份，以及其他方法的 18 份同类候选。'
            '没有新增生成请求，没有改变 S 或任何冻结生成/执行程序。原始审核及证据压缩包保持原样，新判断以本目录文件作为版本化覆盖。', '',
            '| 方向 | 方法 | 用例 | API | 旧标签 | 新标签 | 阶段 |',
            '| --- | --- | --- | --- | --- | --- | --- |']
    for r in changes:
        rows.append(f'| {r["cohort"]} | {r["method"]} | {r["case_id"]} | {r["source_api"]} | '
                    f'{r["previous_label"]} | {r["label"]} | {", ".join(r["stages"])} |')
    rows += ['', '[协议与代码依据](REVIEW_PROTOCOL.md) · [逐例理由及变化](changes.json) · '
             '[审查 A](reviewer_A.jsonl) · [审查 B](reviewer_B.jsonl) · [审核完整性](review_progress.json)', '',
             '原审核仍在 fixed700/fixed805 的 intent_reviews 及原证据包中。新候选 manifest 固定其材料哈希；evidence_sha256.json 固定本轮引用文件。'
             'publication intent_review.json 内 previous_review 保留被覆盖判断。两位 agent 属于同模型体系，路径可见方法，裁决者参与实现；不宣称人工金标准或严格盲审。', '',
             '重建：`python -m baselines.output_policy_review --apply`，然后运行两个 fixed*_report（不传 --method）及 directional_report。'
             '原 fixed*_review_finalize 的 --apply 已转到当前有效审核入口，原 collect 仍可读取原版本。', '']
    (DIRECTORY / 'README.md').write_text('\n'.join(rows))
    result = {'reviewed_programs': len(changes), 'changed_labels': sum(r['label'] != r['previous_label'] for r in changes)}
    # The human layer is distinct from the archived independent-agent revision.
    if (ROOT / 'baselines/reports/human_adjudication_20261210/adjudications.json').exists():
        from .human_adjudication import apply as apply_human
        result['human_adjudication'] = apply_human()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print(json.dumps(publish() if args.apply else collect_revision()[2], ensure_ascii=False))
