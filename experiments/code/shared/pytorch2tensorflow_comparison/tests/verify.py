"""Run native verification on actual argVS records and replay model replies offline."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from experiments.craft_vs_crossprobe.tensorflow2pytorch.code.intent import CHECKS, finalize_audits
from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import worker_lock

from ..code.common import METHODS, read, write
from ..code.prepare_data import inventory, select_values, split_call
from ..code.run_experiment import Campaign

PICKS = {('torch.abs', 4), ('torch.add', 13), ('torch.cat', 0), ('torch.where', 0),
         ('torch.nn.ReLU', 0), ('torch.nn.Linear', 0), ('torch.nn.functional.conv2d', 831)}
CHOICES = {'torch.abs': 'tf.abs', 'torch.add': 'tf.add', 'torch.cat': 'tf.concat',
           'torch.where': 'tf.where', 'torch.nn.ReLU': 'tf.nn.relu',
           'torch.nn.functional.conv2d': 'tf.nn.conv2d', 'torch.nn.Linear': 'tf.linalg.matmul'}
BODIES = {
    'torch.abs': 'result = tf.abs(tensor("v0"))',
    'torch.add': 'result = tf.add(tensor("v0"), tensor("v1"))',
    'torch.cat': 'result = tf.concat([tensor("v0"), tensor("v1")], axis=1)',
    'torch.where': 'result = tf.where(tensor("v0"), tensor("v1"), tensor("v2"))',
    'torch.nn.ReLU': 'result = tf.nn.relu(tensor("v0"))',
    'torch.nn.Linear': 'result = tf.linalg.matmul(tensor("v1"), tensor("v0"), transpose_b=True)',
    'torch.nn.functional.conv2d': '''x = tf.transpose(tensor('v1'), [0, 2, 3, 1])
w = tf.transpose(tensor('v2'), [2, 3, 1, 0])
y = tf.nn.bias_add(tf.nn.conv2d(x, w, strides=1, padding='SAME'), tensor('v0'))
result = tf.transpose(y, [0, 3, 1, 2])''',
}


class OfflineQwen:
    def ask(self, model, messages, path):
        prompt = messages[-1]['content']
        if model == 'qwen-flash':
            source = re.search(r'^Source: (.*)$', prompt, re.M)[1]
            targets = json.loads(re.search(r'^Targets: (.*)$', prompt, re.M)[1])
            answer = json.dumps({'target_api': CHOICES[source] if CHOICES[source] in targets else None,
                                 'reason': 'Offline validation answer'})
        elif 'Propose one deterministic value mutation' in prompt:
            answer = '{"tensor":"v0","operation":"reverse"}'
        else:
            source = re.search(r'"source_api": "([^"]+)"', prompt)[1]
            answer = BODIES[source]
        write(path, {'mode': 'validation_fixture', 'model': model, 'messages': messages, 'content': answer})
        return answer


def quick_checks():
    assert len(list(inventory(3))) == 988
    assert len(list(inventory(0))) == 12329
    raw = {'_id': 'test', 'api': 'torch.cat', 'tensors': [[{'shape': [2], 'dtype': 'torch.int64'}]],
           'dim': [0, 1], 'out': []}
    values = select_values(raw, 1)
    assert values == {'tensors': [{'shape': [2], 'dtype': 'torch.int64'}], 'dim': 1}
    args, kwargs = split_call('torch.einsum', {'equation': 'ab,bc->ac', '*operands': [[1], [2]], 'out': None})
    assert args == ['ab,bc->ac', [1], [2]] and kwargs == {'out': None}
    assert split_call('torch.randn', {'*size': 5, 'dtype': 'float64'}) == ([5], {'dtype': 'float64'})


def check_auditing(campaign, sources, metrics):
    for method in METHODS:
        method_root = campaign.method_root(method)
        rows = read(method_root / 'audits.json')
        successful = [row for row in rows if row['audit_required']]
        if not successful:
            continue
        audited = successful[0]
        evidence = [audited['source_code_path'], audited['target_code_path']]
        reviews = [{'review_id': audited['review_id'], 'reviewer': f'fixture_reviewer_{i}',
                    'reviewer_kind': 'independent_agent', 'label': 'preserved',
                    'checklist': {check: 'pass' for check in CHECKS},
                    'rationale': 'Synthetic review input to verify P counting.', 'evidence_paths': evidence}
                   for i in (1, 2)]
        assert not finalize_audits(rows, reviews[:1])[rows.index(audited)]['counts_as_preserved']
        validated = finalize_audits(rows, reviews)
        assert sum(row['counts_as_preserved'] for row in validated) == 1
        reviews[1].update(label='changed', checklist={**reviews[1]['checklist'], 'core_operation': 'fail'})
        assert not any(row['counts_as_preserved'] for row in finalize_audits(rows, reviews))
        assert metrics[method]['P'] is None and len(sources) == metrics[method]['N']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    quick_checks()
    campaign = Campaign(args.run_name)
    campaign.root.mkdir(parents=True, exist_ok=True)
    client = OfflineQwen()
    with worker_lock(campaign.root):
        rows = campaign.prepare_source(0, picks=PICKS, kind='verification')
        eligible = campaign.prepared()
        print('Source:', [(r['source_api'], r['source_status']) for r in rows], flush=True)
        assert len(eligible) == len(PICKS), [(row['source_api'], row.get('error')) for row in rows]
        docs = read(campaign.docs_path)['apis']
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = {method: pool.submit(campaign.prepare_matcher, method, client, True)
                       for method in ('crossprobe_bert', 'xamt')}
            flash = campaign.prepare_matcher('crossprobe_flash', client)
            mappings = {method: future.result() for method, future in pending.items()}
        mappings['crossprobe_flash'] = flash
        mappings['craft'], craft_docs = campaign.craft_inputs()

        def exercise(method, source):
            local_docs = craft_docs if method == 'craft' else docs
            # Exercise one genuine source through CRAFT's repair route as well as its native route.
            if method == 'craft' and source['source_api'] == 'torch.abs':
                local_docs = {k: v for k, v in craft_docs.items() if k != 'tf.abs'}
            result = campaign.run_case(method, source, mappings.get(method), local_docs, client,
                                       fuzz=method == 'craft' and source['source_api'] == 'torch.abs')
            print(method, source['source_api'], result['status'], flush=True)
            return result

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(exercise, method, source) for method in METHODS for source in eligible]
            results = [future.result() for future in futures]
        metrics = campaign.summarize(eligible)
        check_auditing(campaign, eligible, metrics)
        craft_abs = next(r for r in results if r['method'] == 'craft' and r['source_api'] == 'torch.abs')
        assert craft_abs['executable'] and craft_abs['selected']['index'] == 1
        assert len(craft_abs['descendants']) == 2 and all(d['target_executable'] for d in craft_abs['descendants'])
        linear = next(r for r in results if r['method'] == 'craft' and r['source_api'] == 'torch.nn.Linear')
        assert linear['selected']['index'] == 0 and linear['selected']['numeric_diagnostic']['agrees']
        assert all(r['completed'] == len(PICKS) and r['S'] > 0 for r in metrics.values()), metrics
        tensor = [r for r in results if r['method'] == 'tensorscope' and r['executable']]
        assert all(r['conversion']['tensorflow_operations'] for r in tensor)
        assert all(read(Path(r['attempt']) / 'conversion' / 'joint_constraints.json')['intersection']['satisfiable']
                   for r in tensor)
        convolution = next(r for r in results if r['method'] == 'tensorscope'
                           and r['source_api'] == 'torch.nn.functional.conv2d')
        assert convolution['executable'] and convolution['numeric_diagnostic']['agrees'], convolution
        assert len(convolution['conversion']['frozen_kernel_initializers']) == 2
        campaign.verify_environment()
        report = {'passed': True, 'source_records': len(PICKS), 'local_model_matches': ['bert_v3', 'xamt_sbert'],
                  'offline_qwen_replies': True, 'craft_repair_and_descendants_checked': True,
                  'craft_frozen_module_state_checked': True,
                  'tensorscope_frozen_conv_kernels_checked': True,
                  'six_dimension_review_counting_checked': True, 'methods': metrics}
        write(campaign.root / 'readiness.json', report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
