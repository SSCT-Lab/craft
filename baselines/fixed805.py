"""Explicit DLLens/MirrorFuzz fixed-source adaptations, not full paper fuzzers.

Use the published CRAFT cohort and execution/review harness. All choices and
departures from the papers are frozen in configs/fixed805.json before calling
the model. Never import CRAFT target mappings or historical target programs.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import threading
import time

from experiments.code.shared.checkpoints import atomic_json, digest, json_digest, load, worker_lock
from experiments.code.shared.fixtures import FrozenFixtures, read_jsonl
from experiments.code.shared.intent import build_audit_record, build_source_intent_contract, export_audit_csv
from .fixed805_execution import diagnostic, execute
from .fixed805_inputs import source_case

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / 'baselines/configs/fixed805.json'
WORK = ROOT / 'baselines/work/fixed805'
PROFILE = 'fixed-source-migration-adaptation-v3-tf2pt'


def freeze(path, data):
    if path.exists():
        if load(path) != data:
            raise ValueError(f'Frozen input/protocol changed: {path}')
    else:
        atomic_json(path, data)


def cohort():
    path = ROOT / 'experiments/data/tensorflow/source_cases.jsonl'
    rows = read_jsonl(path)
    cases = [r for r in rows if r['source_status'] == 'eligible']
    if (len(rows) != 1053 or len(cases) != 805 or len({r['case_id'] for r in cases}) != 805
            or len({r['source_api'] for r in cases}) != 178):
        raise ValueError('The published 805-case cohort changed')
    return path, cases


def catalog(docs_path, out):
    """Freeze runtime metadata independently of mappings or experiment outcomes."""
    index, cases = cohort()
    docs = load(docs_path)['apis']
    source_names = sorted({r['source_api'] for r in cases})
    target_names = sorted(n for n in docs if n.startswith('torch.'))
    present = [n for n in source_names if n in docs]
    scope = {'status': 'frozen', 'kind': 'fixed805_runtime_public_api_scope',
             'source_index_sha256': digest(index), 'documentation_sha256': digest(docs_path),
             'policy': 'All eligible source APIs with runtime docs; all PyTorch public APIs from upstream docs collector. No result-based filtering.',
             'frameworks': {'tensorflow': present, 'pytorch': target_names},
             'missing_source_docs': sorted(set(source_names) - set(present)),
             'all_source_cases_remain_in_denominator': True}
    freeze(out / 'scope.json', scope)
    result = {'schema_version': 1, 'status': 'frozen', 'scope_sha256': digest(out / 'scope.json'),
              'metadata_sha256': {'runtime_docs': digest(docs_path)}, 'apis': {},
              'policy': 'Runtime signature/functional documentation, not original MirrorFuzz target_filtered snapshot.'}
    for framework, names in scope['frameworks'].items():
        result['apis'][framework] = [{'name': n, 'params': docs[n].get('signature', ''),
                                     'desc': docs[n].get('doc', '')} for n in names]
    freeze(out / 'catalog.json', result)
    return {'counts': {f: len(v) for f, v in result['apis'].items()}, 'missing': scope['missing_source_docs']}


def match(cache, output):
    from .mirror_cache import validate_cache
    validate_cache(cache, scope_path=cache.parent / 'scope.json')
    original = ROOT / 'baselines/vendor/mirrorfuzz/MirrorFuzz/src/APIsMatcher/Mather.py'
    staging = output / 'matcher'
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / 'Mather.py'
    if target.exists() and digest(target) != digest(original):
        raise ValueError('Working matcher differs from pinned original')
    shutil.copyfile(original, target)
    link = staging / 'results'
    if not link.exists():
        link.symlink_to((cache / 'results').resolve(), target_is_directory=True)
    if link.resolve() != (cache / 'results').resolve():
        raise ValueError('Matcher cache path changed')
    spec = importlib.util.spec_from_file_location('fixed805_official_mather', target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = {r['name'] for r in load(cache / 'catalog.json')['apis']['tensorflow']}
    _, cases = cohort()
    records = {}
    for name in sorted({r['source_api'] for r in cases}):
        path = output / 'api_matches' / f'{name}.json'
        if path.exists():
            record = load(path)
        elif name not in names:
            record = {'status': 'source_documentation_missing', 'operation': {}, 'parameter': {}, 'target_api': None}
        else:
            try:
                with redirect_stdout(io.StringIO()):
                    operation, parameter = module.calc_text_and_sem_sim(name, 'tensorflow', 'pytorch', 'both')
                record = {'status': 'matched' if operation else 'no_operation_match', 'operation': operation,
                          'parameter': parameter, 'target_api': next(iter(operation), None)}
            except (ValueError, IndexError, KeyError) as exc:
                record = {'status': 'matcher_failed', 'error': str(exc), 'target_api': None}
            atomic_json(path, record)
        records[name] = record
    result = {'profile': PROFILE, 'matcher_sha256': digest(original),
              'cache_manifest_sha256': digest(cache / 'cache_manifest.json'), 'mapping': records}
    freeze(output / 'mapping.json', result)
    return dict(Counter(r['status'] for r in records.values()))


def counterpart_template():
    path = ROOT / 'baselines/vendor/dllens/codes/prompt_text/counterpart_collection_prefix.py'
    tree = ast.parse(path.read_text())
    values = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)}
    return values['system_msg'], values['counterpart_query']


def messages(method, case, source, docs, target_api=None):
    contract = ('Fixed-source migration experiment: tensor(key) loads an exact frozen input from source.npz '
                'as a PyTorch tensor with the dtype declared in the original source. Input keys, shapes and dtypes '
                'are supplied below. Preserve values, shapes, dtypes, parameters, defaults, layout, boundary '
                'behavior and output structure. Use tensor(key) instead of loading _arrays or reading files. '
                'Do not generate random inputs, execute TensorFlow, substitute reference outputs or bypass the tested '
                'operation. Assign the computed output to result. Missing source assertions must not be invented. '
                'PyTorch has no string tensor dtype; do not silently encode strings as different data.\n')
    info = json.dumps({k: case[k] for k in ('case_id', 'source_api', 'seed', 'input_bindings', 'frozen_invocation')},
                      ensure_ascii=False, allow_nan=False)
    if method == 'dllens':
        system, template = counterpart_template()
        prompt = (template.replace('[DST_LIB]', 'pytorch').replace('[SRC_LIB]', 'tensorflow')
                  .replace('[SAMPLE_INPUTS]', 'Frozen invocation and tensor(key) descriptors:\n' + info)
                  .replace('[SRC_LIB_FUNC]', 'def tensorflow_call():\n' + '\n'.join('    ' + line for line in source.splitlines()) + '\n    return result'))
        prompt += ('\n' + contract + 'Generate def pytorch_call() using the global tensor(key) loader, '
                   'and then result = pytorch_call(). Return Python only.\nSource public documentation:\n' +
                   json.dumps(docs.get(case['source_api'], {}), ensure_ascii=False)[:6000])
    else:
        system = 'You are a helpful and honest code assistant expert in Deep Learning Frameworks.'
        prompt = (f'Migrate the supplied source test to the similar API {target_api} in PyTorch. '
                  'The source example replaces historical crash code in this explicitly adapted fixed-input experiment; '
                  'preserve its actual computation and boundary parameters instead of inventing a crash.\n' + contract +
                  f'Target API: {target_api}\nSource API: {case["source_api"]}\nFrozen invocation: {info}\n' +
                  'Public API documentation:\n' + json.dumps({n: {k: docs.get(n, {}).get(k, '') for k in ('signature', 'doc')}
                  for n in (case['source_api'], target_api)}, ensure_ascii=False)[:12000] +
                  '\nSimilar source API code:\n' + source + '\nReturn only a JSON object with the key code containing the PyTorch code.')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]


def python_code(content, method):
    value = content.strip()
    if value.startswith('```'):
        value = value.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    if method == 'mirrorfuzz':
        obj = json.loads(value)
        if not isinstance(obj, dict) or not isinstance(obj.get('code'), str):
            raise ValueError('Expected JSON object with string code')
        value = obj['code']
    tree = ast.parse(value)
    if method == 'dllens':
        has_result = any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'result' for t in n.targets) for n in tree.body)
        if not has_result and any(isinstance(n, ast.FunctionDef) and n.name == 'pytorch_call' for n in tree.body):
            value += '\nresult = pytorch_call()\n'
    return value


class GenerationTransportError(RuntimeError):
    pass


class RecordedModel:
    def __init__(self, config, key, reuse_pool=None):
        self.config, self.key = config, key
        self.reuse_pool = load(reuse_pool)['files'] if reuse_pool else {}

    def ask(self, messages, path):
        import requests
        c = self.config
        payload = {'model': c['model'], 'messages': messages, 'temperature': c['temperature'],
                   'enable_thinking': c['enable_thinking'], 'max_tokens': c['max_output_tokens'], 'stream': False}
        fingerprint = json_digest(payload)
        prior = self.reuse_pool.get('cases/' + '/'.join(path.parts[-3:]))
        if not path.exists() and prior and prior['request_sha256'] == fingerprint:
            original = Path(prior['path'])
            if digest(original) != prior['sha256']:
                raise ValueError('Changed recorded request reuse evidence')
            previous = load(original)
            previous['reused_from'] = {'path': str(original), 'sha256': prior['sha256'],
                                      'request_sha256': fingerprint,
                                      'original_status': previous['status']}
            if previous['status'] != 'completed':
                was_dispatched = previous['status'] == 'dispatched'
                previous.update(status='transport_error', error_type='harness_stop_unreplied')
                if was_dispatched:
                    previous['transport'].append({'attempt': len(previous['transport']) + 1,
                                              'http_status': None, 'usage_unknown': True,
                                              'error_type': 'harness_stop_unreplied',
                                              'reconciliation_only_no_request_sent': True})
            atomic_json(path, previous)
        if path.exists():
            previous = load(path)
            if previous['request_sha256'] != fingerprint:
                raise ValueError('Frozen request changed')
            if previous['status'] == 'completed':
                self.validate(previous['response'])
                return previous['response']['choices'][0]['message']['content']
            if previous['status'] == 'transport_error':
                raise GenerationTransportError(previous.get('error_type', 'recorded_transport_error'))
            raise RuntimeError(f'Unresolved request; reconcile before resume: {path}')
        record = {'status': 'dispatched', 'request': payload, 'request_sha256': fingerprint, 'transport': []}
        for attempt in range(c['transport_retries'] + 1):
            atomic_json(path, record)
            started = time.monotonic()
            try:
                response = requests.post(c['base_url'].rstrip('/') + '/chat/completions',
                                         headers={'Authorization': 'Bearer ' + self.key}, json=payload,
                                         timeout=c['request_timeout_seconds'])
            except requests.exceptions.RequestException as exc:
                record['transport'].append({'attempt': attempt + 1, 'http_status': None,
                                            'elapsed_seconds': time.monotonic() - started,
                                            'error_type': type(exc).__name__, 'usage_unknown': True})
                record.update(status='transport_error', error_type=type(exc).__name__)
                atomic_json(path, record)
                raise GenerationTransportError(type(exc).__name__) from exc
            record['transport'].append({'attempt': attempt + 1, 'http_status': response.status_code,
                                        'elapsed_seconds': time.monotonic() - started})
            if response.status_code == 429 and attempt < c['transport_retries']:
                atomic_json(path, record)
                time.sleep(1)
                continue
            if response.status_code != 200:
                record['status'] = 'request_error'
                atomic_json(path, record)
                raise RuntimeError(f'Model returned HTTP {response.status_code}; no automatic replay')
            data = response.json()
            record.update(status='completed', response=data)
            atomic_json(path, record)
            self.validate(data)
            return data['choices'][0]['message']['content']

    def validate(self, data):
        if (data.get('model') != self.config['model'] or
                data['choices'][0]['message'].get('reasoning_content') or
                data.get('usage', {}).get('completion_tokens_details', {}).get('reasoning_tokens', 0)):
            raise RuntimeError('Served model or thinking setting differs from frozen protocol')
        if any(type(data.get('usage', {}).get(k)) is not int for k in ('prompt_tokens', 'completion_tokens')):
            raise RuntimeError('Provider usage is missing')


def feedback(method, execution, numeric):
    if not execution['executable']:
        info = 'The generated target failed: ' + execution.get('error', execution['status'])
    else:
        # DLLens feedback is from its dynamic equivalence validator. No full
        # reference tensor values are leaked into the synthesis prompt.
        info = 'The generated target executes but its output differs from the source: ' + json.dumps(numeric)
    return {'role': 'user', 'content': info[:6000] + '\nRefine the target without changing the frozen inputs or bypassing the operation. ' +
            ('Return Python code.' if method == 'dllens' else 'Return only JSON with the code key.')}


def run_case(method, row, fixture, folder, docs, mapping, client, config, fingerprint):
    terminal = folder / 'terminal.json'
    if terminal.exists():
        old = load(terminal)
        if old['campaign_sha256'] != fingerprint:
            raise ValueError('Case belongs to another campaign')
        for name, expected in old['evidence_sha256'].items():
            if digest(folder / name) != expected:
                raise ValueError(f'Completed evidence changed: {name}')
        return old
    case = source_case(row, fixture)
    freeze(folder / 'source_intent.json', build_source_intent_contract(case))
    target_api = mapping.get(row['source_api'], {}).get('target_api') if method == 'mirrorfuzz' else None
    attempts = []
    if method != 'mirrorfuzz' or target_api:
        conversation = messages(method, case, (fixture / 'source.py').read_text(), docs, target_api)
        for index in range(config['max_generation_attempts_per_case']):
            attempt_dir = folder / f'attempt_{index + 1}'
            try:
                response = client.ask(conversation, attempt_dir / 'request.json')
            except GenerationTransportError as exc:
                execution = {'executable': False, 'status': 'generation_transport_error', 'error': str(exc)}
                item = {'attempt': index + 1, 'execution': execution,
                        'numeric_diagnostic': {'agrees': None, 'used_for_S_or_P': False}}
                atomic_json(attempt_dir / 'result.json', item)
                attempts.append(item)
                break
            try:
                code = python_code(response, method)
            except (ValueError, SyntaxError) as exc:
                execution = {'executable': False, 'status': 'response_format_error', 'error': str(exc)}
                numeric = {'agrees': None, 'used_for_S_or_P': False}
            else:
                saved = attempt_dir / 'target' / 'execution.json'
                if saved.exists():
                    execution = load(saved)
                    if (attempt_dir / 'target/target.py').read_text() != code + '\n':
                        raise ValueError('Saved target differs from its response')
                else:
                    execution = execute('torch', case, fixture, attempt_dir / 'target',
                                        config['execution_timeout_seconds'], body=code)
                numeric = diagnostic(folder.parents[2] / 'source_replay' / row['case_id'], attempt_dir / 'target', config) if execution['executable'] else {'agrees': None, 'used_for_S_or_P': False}
            item = {'attempt': index + 1, 'execution': execution, 'numeric_diagnostic': numeric}
            atomic_json(attempt_dir / 'result.json', item)
            attempts.append(item)
            if execution['executable'] and (method == 'mirrorfuzz' or numeric.get('agrees') is not False):
                break
            conversation += [{'role': 'assistant', 'content': response}, feedback(method, execution, numeric)]
    successful = [a for a in attempts if a['execution']['executable']]
    selected = (next((a for a in successful if a['numeric_diagnostic'].get('agrees') is True), successful[-1])
                if method == 'dllens' and successful else successful[-1] if successful else attempts[-1] if attempts else None)
    execution = dict(selected['execution']) if selected else {'executable': False, 'status': 'no_mapping'}
    if selected and execution['executable']:
        execution['target_code_path'] = str(folder / f'attempt_{selected["attempt"]}' / 'target/target.py')
    audit = build_audit_record(case, method, execution)
    result = {'case_id': row['case_id'], 'source_api': row['source_api'], 'method': method,
              'campaign_sha256': fingerprint, 'terminal': True, 'status': execution['status'],
              'target_api': target_api, 'S_first': int(bool(attempts and attempts[0]['execution']['executable'])),
              'S': int(execution['executable']), 'P': None if execution['executable'] else 0,
              'generation_attempts': len(attempts), 'selected_attempt': selected['attempt'] if selected else None,
              'numeric_agrees': selected['numeric_diagnostic'].get('agrees') if selected else None, 'audit': audit,
              'evidence_sha256': {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob('*') if p.is_file()}}
    atomic_json(terminal, result)
    return result


def summarize(output):
    manifest = load(output / 'campaign.json')
    records = [load(p) for p in sorted((output / 'cases').glob('*/terminal.json'))]
    n = manifest['N']
    counts = Counter(r['status'] for r in records)
    usage = Counter()
    for path in (output / 'cases').glob('*/attempt_*/request.json'):
        request = load(path)
        usage['requests'] += max(1, len(request.get('transport', [])))
        if request['status'] != 'completed': usage['unknown_usage_requests'] += 1
        if request['status'] == 'completed':
            usage['completed_requests'] += 1
            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                usage[key] += request['response']['usage'].get(key, 0)
    result = {'method': manifest['method'], 'profile': PROFILE, 'direction': 'tensorflow2pytorch',
              'N': n, 'completed': len(records), 'complete': len(records) == n,
              'S_first': sum(r['S_first'] for r in records), 'S': sum(r['S'] for r in records),
              'P': None, 'intent_reviews_pending': sum(r['S'] for r in records),
              'numeric_agrees': sum(r['numeric_agrees'] is True for r in records),
              'numeric_diagnostic_is_P': False, 'status_counts': dict(counts), 'usage': dict(usage),
              'strict_equal_budget_vs_historical_craft': False}
    result['usage'].update(accounting_unknown=bool(usage['unknown_usage_requests']),
                           unknown_usage_requests=usage['unknown_usage_requests'],
                           token_totals_are_known_lower_bounds=bool(usage['unknown_usage_requests']),
                           request_count_definition='Client dispatch attempts; unreplied request usage is unknown.')
    result['S_over_N'] = result['S'] / n if len(records) == n else None
    result['S_first_over_N'] = result['S_first'] / n if len(records) == n else None
    atomic_json(output / 'summary.json', result)
    audits = [r['audit'] for r in records]
    atomic_json(output / 'audits.json', audits)
    export_audit_csv(audits, output / 'review_template.csv')
    columns = ['case_id', 'source_api', 'method', 'status', 'target_api', 'S_first', 'S', 'P', 'generation_attempts', 'selected_attempt', 'numeric_agrees']
    with (output / 'case_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader(); writer.writerows(records)
    return result


def campaign(args):
    config = load(args.protocol)
    if args.source_reference:
        config['source_reference_manifest'] = str(args.source_reference.resolve())
    versions = {k: importlib.metadata.version(k) for k in config['versions']}
    if versions != config['versions']:
        raise ValueError(f'Framework versions differ: {versions}')
    index, rows = cohort()
    docs = load(args.docs)['apis']
    mapping = load(args.mapping)['mapping'] if args.method == 'mirrorfuzz' else {}
    assets = [Path(__file__), args.protocol, args.docs, index,
              index.parent / 'tf_test_cases.json',
              ROOT / 'baselines/fixed805_execution.py', ROOT / 'baselines/fixed805_worker.py', ROOT / 'baselines/fixed805_inputs.py',
              ROOT / 'baselines/fixed700.py', ROOT / 'experiments/code/shared/execution.py',
              ROOT / 'experiments/code/shared/reverse/execution.py',
              ROOT / 'experiments/code/shared/numeric_oracle.py', ROOT / 'experiments/code/shared/intent.py']
    assets.extend(index.parent / name for name in sorted({r['fixture']['archive'] for r in rows}))
    if args.method == 'mirrorfuzz': assets.append(args.mapping)
    else: assets.append(ROOT / 'baselines/vendor/dllens/codes/prompt_text/counterpart_collection_prefix.py')
    if args.source_reference:
        assets.append(args.source_reference.resolve())
    if args.reuse_requests:
        assets.append(args.reuse_requests.resolve())
        assets.extend(Path(r['path']) for r in load(args.reuse_requests)['files'].values())
    manifest = {'profile': PROFILE, 'method': args.method, 'N': len(rows), 'config': config,
                'versions': versions, 'platform': platform.platform(), 'machine': platform.machine(),
                'source_case_ids': [r['case_id'] for r in rows],
                'request_reuse_manifest': str(args.reuse_requests.resolve()) if args.reuse_requests else None,
                'assets': {str(p.resolve()): digest(p) for p in assets}}
    freeze(args.output / 'campaign.json', manifest)
    fingerprint = json_digest(manifest)
    fixture_root = args.output / 'fixtures'
    with FrozenFixtures(index.parent) as frozen:
        for row in rows:
            frozen.extract(row, fixture_root / row['case_id'])
    from .fixed805_execution import ensure_source_replay
    ensure_source_replay(rows, fixture_root, args.output.parent / 'source_replay', config)
    key = args.key_file.read_text().strip() if args.key_file else os.environ['DASHSCOPE_API_KEY']
    client = RecordedModel(config, key, args.reuse_requests)
    pending = [r for r in rows if not (args.output / 'cases' / r['case_id'] / 'terminal.json').exists()]
    # Verify all previous receipts without issuing requests before resuming.
    for row in rows:
        if row not in pending:
            run_case(args.method, row, fixture_root / row['case_id'], args.output / 'cases' / row['case_id'], docs, mapping, client, config, fingerprint)
    pending = pending[:args.max_cases] if args.max_cases else pending
    count = len(rows) - len([r for r in rows if not (args.output / 'cases' / r['case_id'] / 'terminal.json').exists()])
    with ThreadPoolExecutor(max_workers=config['workers']) as pool:
        futures = [pool.submit(run_case, args.method, row, fixture_root / row['case_id'],
                               args.output / 'cases' / row['case_id'], docs, mapping, client, config, fingerprint) for row in pending]
        try:
            for future in as_completed(futures):
                future.result()
                count += 1
                if count % 25 == 0:
                    summary = summarize(args.output)
                    print(f'{args.method}: {count}/805, S_first={summary["S_first"]}, S={summary["S"]}', flush=True)
        except BaseException:
            for future in futures: future.cancel()
            raise
    return summarize(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('catalog')
    prep.add_argument('--docs', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    matching = sub.add_parser('match')
    matching.add_argument('--cache', type=Path, required=True)
    matching.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('run')
    run.add_argument('--method', choices=['dllens', 'mirrorfuzz'], required=True)
    run.add_argument('--protocol', type=Path, default=DEFAULT_PROTOCOL)
    run.add_argument('--docs', type=Path, default=WORK / 'runtime_docs.json')
    run.add_argument('--mapping', type=Path)
    run.add_argument('--key-file', type=Path)
    run.add_argument('--source-reference', type=Path)
    run.add_argument('--reuse-requests', type=Path)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--max-cases', type=int)
    report = sub.add_parser('summarize')
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    with worker_lock(args.output):
        if args.command == 'catalog': result = catalog(args.docs, args.output)
        elif args.command == 'match': result = match(args.cache.resolve(), args.output)
        elif args.command == 'run': result = campaign(args)
        else: result = summarize(args.output)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
