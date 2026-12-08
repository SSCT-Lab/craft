"""Recheck the historical pre-policy 17-case snapshot; current P lives in the revision."""
from __future__ import annotations

import ast
from collections import Counter
import json
import hashlib
import subprocess
from pathlib import Path

import numpy as np

from experiments.code.shared.checkpoints import atomic_json, digest, load
from experiments.code.gandalf.src.gandalf_baseline.output import compare_arrays

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'baselines/reports/fixed805/gandalf_uncertain_audit'
BASE_COMMIT = '81ade9e957e85855bf7046109bf2f5e3bc9e26a6'


def original_blob(path):
    return subprocess.check_output(['git', 'show', BASE_COMMIT + ':' + path.relative_to(ROOT).as_posix()], cwd=ROOT)


# These notes were authored after reading every complete frozen source/binding,
# the native operator implementations, adapter, worker and original judgments.
# They are not automatic labels inferred from numeric agreement.
NOTES = {
    'tfpt-4969877b55487f13': '空批[0,4,4,1]，2×2/stride2 SAME实际无补边；空批池化保持，raw通道轴在第二维。',
    'tfpt-b7687c02bc52ec41': 'float64[1,4,4,2]，2×2/stride1 VALID，每窗四项均值及双精度保持；raw为NCHW。',
    'tfpt-d58ab744feaac2a8': 'float32[1,4,4,1]，2×2/stride2 VALID，四个非重叠窗口保持；raw [1,1,2,2]不同于源[1,2,2,1]。',
    'tfpt-9ff2948d5e2f8cf5': 'float32[1,3,3,3,1]，单位核/stride2 SAME无需补边，各空间轴取0、2位置；raw为NCDHW。',
    'tfpt-0232c654f66b53c1': 'float32[1,3,3,3,3]，2³/stride2 VALID，每通道首个八元素窗口平均保持；raw为NCDHW。',
    'tfpt-0a2b870708e303c2': 'float32[1,7,7,7,1]，2³/stride3 VALID，空间起点0、3的八元素窗口保持；raw为NCDHW。',
    'tfpt-0df65dcdae57df05': '空批[0,8,8,8]，3×3/stride2 SAME；原生补零但本例没有非空负值窗口，不虚构补零反例；raw为空NCHW。',
    'tfpt-1fd967ece6095214': 'float32[1,3,3,3,3]，2³/stride2 VALID，每通道首个八元素窗口最大值保持；raw为NCDHW。',
    'tfpt-0adbb190407ac937': '空批[0,112,112,112,64]，2³/stride2 VALID，三空间轴减半与空批保持；raw通道轴顺序不同。',
    'tfpt-5c7248a8312ef841': '空float32[0,6]到[0,2,3]，原生reshape(-1,2,3)推断0正确，decoder又换成raw [0,3,2]。',
    'tfpt-a3ab40cba9778e64': 'float32[4,10,10,4]，transport和encoder抵消后切片[:,5:6,2:5,:]正确；decoder输出raw [4,4,1,3]。',
    'tfpt-79756b20bf40a9f6': 'float32[4,4,4,4]全选切片，size=-1按剩余长度4绑定正确；raw虽同shape，decoder仍改变非空数据的轴顺序。',
    'tfpt-049f586e84f00254': 'bool[1,2,1,3]取形状，轴值和单例维保持；描述写int64，但实际冻结源未传out_type，默认int32，不能按描述虚构参数。',
    'tfpt-4b9221385cb6d38f': 'float64[2,3,4]取形状，真实输入的全部维度正确；源返回int32 Tensor，目标返回torch.Size。',
    'tfpt-055f12f787b2fd7e': 'float32[2,3]取形状，真实输入轴值[2,3]保持；无构造int32 Tensor的目标步骤。',
    'tfpt-25cfece4f0e933b6': 'int32[5]取形状，数据中的零不影响维度提取；目标Size([5])不等于已证明满足源Tensor类型边界。',
    'tfpt-50bbad4984b6541b': '冻结源为普通float32[3,4]张量的tf.shape，未构造稀疏张量；目标正确提取[3,4]，但返回容器不同。',
}


def report() -> dict:
    dest = ROOT / 'experiments/craft_vs_gandalf/tensorflow2pytorch/migration_results'
    original = json.loads(original_blob(dest / 'intent_review.json'))
    selected = [r for r in original['programs'] if r['label'] == 'uncertain']
    if {r['case_id'] for r in selected} != set(NOTES) or len(selected) != 17:
        raise ValueError('The manually reviewed set changed')
    manifest_path = ROOT / 'baselines/reports/fixed805/intent_reviews/manifest.json'
    materials = {r['review_id']: r for r in load(manifest_path)['cases']}
    rows = []
    for review in selected:
        entry = materials[review['review_id']]
        material_path = Path(entry['material_path'])
        if digest(material_path) != entry['material_sha256']:
            raise ValueError('Frozen material changed')
        material = load(material_path)
        for name, sha in material['evidence_sha256'].items():
            if digest(Path(name)) != sha:
                raise ValueError('Original source/target evidence changed')
        folder = Path(review['target_code_path']).parent
        attempts = sorted(p.name for p in folder.parent.glob('attempt_[0-9][0-9][0-9][0-9]'))
        if attempts != ['attempt_0001']:
            raise ValueError('This case is not a single original execution')
        terminal_path = folder.parent / 'terminal.json'
        terminal = load(terminal_path)
        for receipt in terminal['receipts']:
            if digest(Path(receipt['path'])) != receipt['sha256']:
                raise ValueError('Gandalf terminal receipt changed')
        binding, execution, reference = (load(folder / name) for name in
                                          ('binding.json', 'execution.json', 'reference.json'))
        raw = execution['target_output']
        target = execution['target_in_source_layout']
        with np.load(folder / 'reference_outputs.npz', allow_pickle=False) as archive:
            source = archive[reference['source_output']['npz_key']]
        details = {'source_shape': list(source.shape), 'source_dtype': str(source.dtype),
                   'native_output_type': raw['type']}
        with np.load(folder / 'target_outputs.npz', allow_pickle=False) as archive:
            if binding['op'] == 'Shape':
                category = 'shape_return_container'
                if raw['type'] != 'Size' or raw['tree']['type'] != 'torch.Size' or target is not None:
                    raise ValueError('Native shape output boundary changed')
                values = [archive[item['npz_key']].item() for item in raw['tree']['items']]
                details.update(source_values=source.tolist(), target_size_values=values,
                               size_values_match_source=values == source.tolist(),
                               target_has_tensor_dtype=False,
                               serialized_scalar_dtypes=[str(archive[item['npz_key']].dtype) for item in raw['tree']['items']])
                if not details['size_values_match_source'] or str(source.dtype) != 'int32':
                    raise ValueError('Shape value/dtype facts differ from manual reading')
                boundary = ('Shape.forward直接返回x.shape；worker未把Size转成Tensor。归档中int64是Python整数序列化类型，'
                            '不能当作真实int64 Tensor。当前规范未决定Size是否可替代源int32 Tensor，保留uncertain。')
            else:
                category = 'native_vs_source_layout_boundary'
                raw_array = archive[raw['tree']['npz_key']]
                normalized = archive[target['tree']['npz_key']]
                perm = binding['canonical_to_native_permutation']
                inverse = np.argsort(perm).tolist()
                restored = raw_array.transpose(inverse)
                if not binding['restore_output_layout'] or not np.array_equal(restored, normalized, equal_nan=True):
                    raise ValueError('Saved normalized output is not the declared inverse permutation')
                numeric = compare_arrays(source, normalized)
                if not numeric['match']:
                    raise ValueError('Source-layout diagnostic disagrees; further manual review needed')
                details.update(raw_shape=list(raw_array.shape), normalized_shape=list(normalized.shape),
                               raw_dtype=str(raw_array.dtype), normalized_dtype=str(normalized.dtype),
                               canonical_to_native_permutation=perm, inverse_permutation=inverse,
                               inverse_exactly_matches_saved_diagnostic=True,
                               normalized_vs_reference_diagnostic=numeric,
                               raw_exactly_matches_source=bool(np.array_equal(raw_array, source, equal_nan=True)))
                boundary = ('原生Torch核心计算保持；worker在Torch执行区间之后经detach/cpu/numpy及transpose保存恢复布局的ndarray，'
                            '同时保留raw Tensor为target_output。已执行逆变换，但原协议没有明确把该诊断副本定义为目标返回值。'
                            '不能只因诊断数值相同改成preserved，也不能称未进行布局恢复；保留uncertain。')
        assertions = sum(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(material['source_code'])))
        if assertions:
            raise ValueError('Unexpected source assertions require review')
        proofs = dict(material['evidence_sha256'])
        for name in ['target_outputs.npz', 'reference.json', 'reference_outputs.npz', 'completed.json']:
            proofs[str(folder / name)] = digest(folder / name)
        proofs[str(terminal_path)] = digest(terminal_path)
        rows.append({'case_id': review['case_id'], 'review_id': review['review_id'],
                     'source_api': review['source_api'], 'category': category,
                     'original_reviewers': [r['reviewer'] for r in review['reviewers']],
                     'original_label': review['label'], 'audit_conclusion': 'retain_uncertain',
                     'manual_case_analysis': NOTES[review['case_id']], 'output_boundary_analysis': boundary,
                     'details': details, 'attempt_directories': attempts, 'retry_count': 0,
                     'LLM_requests': 0, 'source_property_assertions': assertions,
                     'numeric_diagnostic_used_to_assign_P': False,
                     'material_sha256': digest(material_path), 'evidence_sha256': proofs})
    result = {'audit_date': '2026-12-09', 'reviewer': 'root_followup_auditor',
              'reviewer_is_implementation_author': True, 'additional_independent_review_claimed': False,
              'N': 17, 'category_counts': dict(Counter(r['category'] for r in rows)),
              'native_retry_count': 0, 'new_model_requests': 0,
              'target_reexecution_performed': False, 'saved_outputs_and_source_checked': True,
              'source_snapshot_commit': BASE_COMMIT,
              'historical_audit_superseded_by': 'baselines/reports/output_policy_20261209/README.md',
              'published_P_before': json.loads(original_blob(dest / 'summary.json'))['P'], 'published_labels_changed': False,
              'protocol_changed': False, 'case_ids_removed_from_denominator': [],
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(original_blob(p)).hexdigest() for p in
                                [dest / 'intent_review.json', dest / 'summary.json', manifest_path,
                                 ROOT / 'baselines/reports/fixed805/intent_reviews/REVIEW_PROTOCOL.md']},
              'cases': rows}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT / 'audit.json', result)
    return {k: result[k] for k in ('N', 'category_counts', 'native_retry_count',
                                    'published_P_before', 'published_labels_changed')}


if __name__ == '__main__':
    print(json.dumps(report(), ensure_ascii=False))
