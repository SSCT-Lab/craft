"""Durable V3 retry restricted to eight R1-failed segment mean/sum seeds."""
import os
import sys

sys.dont_write_bytecode = True
for _key, _value in {'CUDA_VISIBLE_DEVICES': '-1', 'TF_CPP_MIN_LOG_LEVEL': '3',
                     'TF_ENABLE_ONEDNN_OPTS': '0', 'OMP_NUM_THREADS': '1',
                     'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                     'TF_NUM_INTRAOP_THREADS': '1', 'TF_NUM_INTEROP_THREADS': '1'}.items():
    os.environ[_key] = _value

import argparse
import ast
import copy
import json
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent
sys.path.insert(0, str(V2 / 'code'))
import fix_common as common

read, sha, atomic = common.read, common.sha, common.atomic
full, FileLock, event = common.full, common.FileLock, common.event
EXP, OLD = common.EXP, common.OLD
APIS = frozenset({'tf.math.segment_mean', 'tf.math.segment_sum'})
VARIANT = 'craft_fixed_v3_segment_ids_parameter_adaptation'
runner = common.load_module('_craft_segment_retry_frozen_v2_runner', V2 / 'code/run_retry.py')
runner.ROOT = ROOT
# The inherited one_case launches its own __file__ as the child worker.
runner.__file__ = str(Path(__file__).resolve())


def install_adapter():
    """Only this private adapter instance sees the V3 numeric implementation."""
    numeric = common.load_module('_craft_segment_numeric_v3', ROOT / 'mapping/mapping_v3.py')
    adapter = common.load_module('_craft_segment_private_fixed_adapter_v3', V2 / 'code/fixed_adapter.py')
    adapter.numeric = numeric
    assert APIS <= adapter.SEMANTIC_APIS
    sys.modules['fixed_adapter'] = adapter
    return adapter, numeric


def configuration():
    cfg = read(ROOT / 'configs/retry.json')
    assert cfg['expected_cases'] == 8 and cfg['variant'] == VARIANT
    assert not cfg['crossprobe_execution_authorized'] and not cfg['previous_successful_cases_rerun']
    assert cfg['per_task_http_attempts'] == 14 and cfg['case_workers'] == 2 and cfg['batch_size'] == 50
    gen = read(EXP / cfg['base_protocol'])
    gen.update(model=cfg['model'], repair_bound=cfg['repair_bound'], fuzzing_bound=cfg['fuzzing_bound'])
    cfg['_generation'] = gen
    return cfg


def select_cases():
    """Derive the cohort from immutable R1 terminals, never from a hand list."""
    campaign = read(V2 / 'runs/r1/campaign.json')
    previous = {r['case_id']: r for r in read(OLD / 'records_all.json')
                if r['group'] == 'craft_completed_map'}
    selected = []
    lineage = []
    for index, case in enumerate(campaign['cases']):
        task = V2 / 'runs/r1/t' / f'{index:04d}'
        assert full.terminal_valid(task), 'R1 must be fully terminal before selecting V3'
        terminal_path = task / 'terminal.json'
        terminal = read(terminal_path)
        record_path = Path(terminal['record_path'])
        record = read(record_path)
        if record['executable'] or case['tf_api'] not in APIS:
            continue
        assert record['case_id'] == case['case_id'] and not previous[case['case_id']]['executable']
        assert common.fixture_ok(case), 'Original source fixture changed'
        row = copy.deepcopy(case)
        row.update(v3_parent_r1_index=index, v3_parent_r1_executable=False,
                   v3_parent_r1_status=record['status'])
        selected.append(row)
        lineage.append(dict(case_id=case['case_id'], r1_index=index,
                            old_f1_index=case['original_case_index'],
                            terminal_path=str(terminal_path), terminal_sha256=sha(terminal_path),
                            record_path=str(record_path), record_sha256=sha(record_path),
                            old_f1_executable=False, r1_executable=False))
    assert len(selected) == len({c['case_id'] for c in selected}) == 8
    return selected, lineage


def cases():
    stored = read(ROOT / 'inputs/retry_cases.json')
    selected, lineage = select_cases()
    # Metadata may explicitly document V3; all source/case fields remain intact.
    for actual, expected in zip(stored, selected):
        a, e = copy.deepcopy(actual), copy.deepcopy(expected)
        a.pop('craft_mapping'); e.pop('craft_mapping')
        assert a == e
    assert len(stored) == 8 and read(ROOT / 'inputs/preparation.json')['cohort_lineage'] == lineage
    return stored


def _result_call(path):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    calls = [n.value for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'result' for t in n.targets)]
    assert len(calls) == 1 and isinstance(calls[0], ast.Call)
    return calls[0]


def _array_key(node):
    keys = [n.slice.value for n in ast.walk(node) if isinstance(n, ast.Subscript)
            and isinstance(n.value, ast.Name) and n.value.id == '_arrays'
            and isinstance(n.slice, ast.Constant)]
    assert len(keys) == 1
    return keys[0]


def audit_source_roles(case, target_path=None):
    """Explicitly check actual executable-source roles, including BF16 storage."""
    import numpy as np
    from frozen_binding import _bf16_as_float32
    encoded = read(case['frozen_case_path'])
    call = _result_call(case['source_code_path'])
    assert ast.unparse(call.func) == case['tf_api'] and not call.args
    kwargs = {v.arg: v.value for v in call.keywords}
    assert set(kwargs) == {'data', 'segment_ids'}
    assert ast.literal_eval(kwargs['segment_ids']) == encoded['segment_ids']
    data = kwargs['data']
    assert ast.unparse(data.func) == 'tf.convert_to_tensor'
    dtype_name = encoded['data'].get('declared_dtype') or encoded['data']['dtype']
    assert ast.unparse(next(k.value for k in data.keywords if k.arg == 'dtype')) == 'tf.' + dtype_name
    source_key = _array_key(data)
    with np.load(case['inputs_path'], allow_pickle=False) as frozen, \
            np.load(case['source_inputs_path'], allow_pickle=False) as source:
        expected = frozen[encoded['data']['__ndarray__']]
        if dtype_name == 'bfloat16':
            expected = _bf16_as_float32(expected)
        actual = source[source_key]
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes(), 'Prepared source data differs from frozen role'
        if target_path is not None:
            target_call = _result_call(target_path)
            assert ast.literal_eval(target_call.args[0]) == case['tf_api']
            params = target_call.args[1]
            assert isinstance(params, ast.Dict)
            values = {ast.literal_eval(k): v for k, v in zip(params.keys, params.values)}
            assert set(values) == {'data', 'segment_ids'}
            assert ast.literal_eval(values['segment_ids']) == encoded['segment_ids']
            assert ast.unparse(values['data'].func) == 'torch.as_tensor'
            assert ast.unparse(next(k.value for k in values['data'].keywords if k.arg == 'dtype')) == 'torch.' + dtype_name
            with np.load(Path(target_path).with_suffix('.npz'), allow_pickle=False) as target:
                target_data = target[_array_key(values['data'])]
                assert target_data.dtype == actual.dtype and target_data.shape == actual.shape
                assert target_data.tobytes() == actual.tobytes(), 'Target/source prepared role mismatch'
    return dict(passed=True, actual_source_roles=['data', 'segment_ids'],
                source_call=ast.unparse(call), declared_dtype=dtype_name,
                ids_literal_equal=True, data_storage_equal=True,
                target_roles_checked=target_path is not None,
                bfloat16_policy='Explicit RNE normalization of frozen float32 storage to source BF16 representation',
                semantic_preservation_verdict_produced=False)


def prepare():
    assert not (ROOT / 'READY.json').exists(), 'V3 is already frozen'
    full.assert_lock(read(V2 / 'READY.json')['artifact_lock'])
    selected, lineage = select_cases()
    _, numeric = install_adapter()
    cfg = read(V2 / 'configs/retry.json')
    cfg.update(variant=VARIANT, expected_cases=8,
               cohort_rule='R1 terminal executable=false AND tf_api in {tf.math.segment_mean,tf.math.segment_sum}; old F1 also false',
               parent_run='craft_fix_20261117/runs/r1', parent_variant='craft_fixed_mapping_binding_semantics_v2',
               campaign_max_http_attempts=8 * cfg['per_task_http_attempts'],
               campaign_max_accounted_tokens=8 * cfg['per_task_accounted_tokens'],
               r1_terminal_results_modified=False, r1_successful_cases_rerun=False,
               metrics={'S': "Original frozen seed's V3 exported Torch target completes in existing unified executor",
                        'retry_success_rate': 'S/8; only the selected eight R1 failures are evaluated',
                        'P': 'Successful retries need two independent reviewers or adjudication; offline numerical QA is not P',
                        'scope': 'No full-805 V3 rate or cross-version cumulative total is computed by this driver'})
    mapping = read(V2 / 'inputs/mapping_v2.json')
    mapping.update(variant=VARIANT, inherited_mapping_sha256=sha(V2 / 'inputs/mapping_v2.json'))
    for api in APIS:
        mapping['details'][api].update(numeric.MAPPING_DETAILS[api],
                                      implementation='v3.mapping.mapping_v3.dispatch',
                                      revision_scope='Python list segment_ids parameter adaptation; BF16 ordered accumulation')
    for case in selected:
        case['craft_mapping'] = mapping['details'][case['tf_api']]
    atomic(ROOT / 'configs/retry.json', cfg)
    atomic(ROOT / 'inputs/mapping_v2.json', mapping)
    # Keep the inherited worker's input filename; content is versioned above.
    atomic(ROOT / 'inputs/retry_cases.json', selected)
    docs_path = ROOT / 'inputs/documentation.json'
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_bytes((V2 / 'inputs/documentation.json').read_bytes())
    role_checks = {c['case_id']: audit_source_roles(c) for c in selected}
    manifest = dict(variant=VARIANT, N=8, cohort_lineage=lineage,
                    source_campaign_sha256=sha(OLD / 'campaign.json'),
                    old_records_sha256=sha(OLD / 'records_all.json'),
                    parent_r1_campaign_sha256=sha(V2 / 'runs/r1/campaign.json'),
                    inherited_v2_ready_sha256=sha(V2 / 'READY.json'),
                    actual_source_role_checks=role_checks,
                    source_fixtures={c[p]: c[h] for c in selected for p, h in (
                        ('source_code_path', 'source_sha256'), ('inputs_path', 'inputs_sha256'),
                        ('frozen_case_path', 'frozen_case_sha256'), ('source_inputs_path', 'source_inputs_sha256'))})
    atomic(ROOT / 'inputs/preparation.json', manifest)
    return dict(prepared_N=8, real_http_requests=0, source_roles_verified=8, ready=False)


def worker(case_file, output, run, offline=False):
    install_adapter()
    if not offline:
        return runner.worker(case_file, output, Path(run), offline=False)
    attempts = []
    def forbidden(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError('Network forbidden in V3 offline validation')
    with patch('socket.socket.connect', forbidden), patch('socket.create_connection', forbidden):
        result = runner.worker(case_file, output, Path(run), offline=True)
    assert not attempts and result['accounting']['http_attempts'] == 0
    result['offline_network_attempts'] = len(attempts)
    result['variant'] = VARIANT
    atomic(Path(output) / 'method_result.json', result)
    return result


def validation_hashes():
    paths = list((ROOT / 'code').glob('*.py')) + list((ROOT / 'configs').glob('*.json'))
    paths += list((ROOT / 'inputs').glob('*.json')) + [ROOT / 'mapping/mapping_v3.py', ROOT / 'README.md']
    return {str(p.resolve()): sha(p) for p in paths}


def validate():
    """Run offline child workers and independent exported programs, never APIs."""
    assert not (ROOT / 'READY.json').exists(), 'Validate before freezing'
    cfg = configuration()
    cs = cases()
    before = validation_hashes()
    full.assert_lock(read(V2 / 'READY.json')['artifact_lock'])
    out = ROOT / 'validation/integration' / uuid.uuid4().hex[:8]
    out.mkdir(parents=True)
    rows = []
    for i, case in enumerate(cs):
        output = out / 't' / f'{i:04d}' / 'a/001'
        output.mkdir(parents=True)
        atomic(output / 'case.json', case)
        cmd = [cfg['_generation']['method_python'], '-B', '-X', 'utf8', str(Path(__file__).resolve()),
               '--worker', '--offline', '--case', str(output / 'case.json'), '--output', str(output), '--run', str(out)]
        child = subprocess.run(cmd, env=common.child_environment(case['seed'], {'PYTHONDONTWRITEBYTECODE': '1'}),
                               capture_output=True, text=True, encoding='utf-8', errors='replace',
                               timeout=cfg['method_timeout_seconds'])
        (output / 'stdout.txt').write_text(child.stdout, encoding='utf-8')
        (output / 'stderr.txt').write_text(child.stderr, encoding='utf-8')
        row = dict(index=i, case_id=case['case_id'], source_api=case['tf_api'], worker_returncode=child.returncode)
        if child.returncode or not (output / 'method_result.json').exists():
            row.update(passed=False, error='offline worker failed', stderr_tail=child.stderr[-2000:])
        else:
            result = read(output / 'method_result.json')
            target = result.get('target_code_path')
            row.update(status=result['status'], fake_calls=result['accounting'].get('fake_calls', 0),
                       real_http_requests=result['accounting']['http_attempts'],
                       network_attempts=result.get('offline_network_attempts'), source_unchanged=common.fixture_ok(case),
                       target_code_path=target, method_result_path=str(output / 'method_result.json'))
            try:
                row['actual_source_target_roles'] = audit_source_roles(case, target) if target else {'passed': False}
                row['passed'] = (result['status'] in {'completed', 'executable_candidate_inconsistency'}
                                 and result['executable'] and bool(target) and row['source_unchanged']
                                 and row['real_http_requests'] == row['network_attempts'] == 0
                                 and row['actual_source_target_roles']['passed'])
            except Exception as exc:
                row.update(passed=False, error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
        atomic(out / 'case_checks.json', rows)
    def replay(row):
        index = row['index']
        case = cs[index]
        target = row.get('target_code_path')
        if not target:
            return dict(index=index, case_id=case['case_id'], passed=False, reason='No exported target')
        ex = common.execute_target(Path(target).read_text(encoding='utf-8'), out / 'replays' / f'{index:04d}',
                                   python_executable=cfg['_generation']['method_python'], timeout_seconds=60,
                                   seed=case['seed'], expected_api=case['pytorch_api'])
        return dict(index=index, case_id=case['case_id'], passed=bool(ex['executable']), execution=ex,
                    target_code_sha256=sha(target), target_inputs_sha256=sha(Path(target).with_suffix('.npz')))
    with ThreadPoolExecutor(max_workers=2) as pool:
        replays = [future.result() for future in as_completed([pool.submit(replay, row) for row in rows])]
    unchanged = all(sha(p) == value for p, value in before.items())
    full.assert_lock(read(V2 / 'READY.json')['artifact_lock'])
    report = dict(passed=len(rows) == len(replays) == 8 and all(r['passed'] for r in rows + replays) and unchanged,
                  purpose='Offline fake-client production workers and independent exported target replay; excluded from formal S/P',
                  N=8, variant=VARIANT, real_http_requests=0,
                  network_attempts=sum(r.get('network_attempts') or 0 for r in rows),
                  code_hashes=before, core_implementation_unchanged=unchanged,
                  case_checks=rows, artifact_replays=sorted(replays, key=lambda r: r['index']), directory=str(out))
    atomic(out / 'verification.json', report)
    atomic(ROOT / 'validation/integration_verification.json', report)
    return dict(passed=report['passed'], N=8, offline_worker_checks=len(rows),
                independent_target_replays=len(replays), real_http_requests=0,
                failed_checks=[r for r in rows if not r['passed']],
                failed_replays=[r for r in replays if not r['passed']], directory=str(out))


def freeze(mapping_qa):
    assert not (ROOT / 'READY.json').exists(), 'V3 is already frozen'
    verification = read(ROOT / 'validation/integration_verification.json')
    assert verification['passed'] and verification['N'] == 8 and verification['real_http_requests'] == 0
    assert all(sha(p) == value for p, value in verification['code_hashes'].items()), 'Code/input changed since validation'
    qa_path = Path(mapping_qa).resolve()
    qa = read(qa_path)
    assert qa['passed'], 'Mapping numerical QA must pass'
    assert qa['mapping_runtime_sha256'] == sha(ROOT / 'mapping/mapping_v3.py')
    assert qa['real_http_requests'] == 0 and len(qa['cases']) == 8 and all(c['passed'] for c in qa['cases'])
    assert {c['case_id'] for c in qa['cases']} == {c['case_id'] for c in cases()}
    inherited = read(V2 / 'READY.json')
    full.assert_lock(inherited['artifact_lock'])
    manifest = read(ROOT / 'inputs/preparation.json')
    locks = dict(inherited['artifact_lock'])
    locks.update(validation_hashes())
    locks[str((V2 / 'READY.json').resolve())] = sha(V2 / 'READY.json')
    locks[str((V2 / 'runs/r1/campaign.json').resolve())] = manifest['parent_r1_campaign_sha256']
    locks.update(manifest['source_fixtures'])
    for row in manifest['cohort_lineage']:
        locks[row['terminal_path']] = row['terminal_sha256']
        locks[row['record_path']] = row['record_sha256']
    for path in [ROOT / 'validation/integration_verification.json', qa_path]:
        locks[str(path)] = sha(path)
    for path in (ROOT / 'validation').glob('test_*.py'):
        locks[str(path.resolve())] = sha(path)
    full.assert_lock(locks)
    ready = dict(schema_version=1, passed=True, N=8, variant=VARIANT,
                 inherited_v2_ready_sha256=sha(V2 / 'READY.json'), artifact_lock=locks,
                 verification_sha256=sha(ROOT / 'validation/integration_verification.json'),
                 mapping_qa_path=str(qa_path), mapping_qa_sha256=sha(qa_path),
                 real_http_requests=0, formal_run_name='r2',
                 scope='Eight segment mean/sum R1 failures only; R1 terminals unchanged; no CrossProbe or prior successes')
    atomic(ROOT / 'READY.json', ready)
    return dict(ready=True, N=8, locked_files=len(locks), ready_sha256=sha(ROOT / 'READY.json'))


def summarize(run):
    from intent import finalize_audits, read_review_csv
    campaign = read(run / 'campaign.json')
    assert campaign['N'] == len(campaign['cases']) == 8
    records, audits = [], []
    for index in range(8):
        task = run / 't' / f'{index:04d}'
        if full.terminal_valid(task):
            terminal = read(task / 'terminal.json')
            records.append(read(terminal['record_path']))
            audits.append(read(terminal['audit_path']))
    reviews = read_review_csv(run / 'reviews.csv') if (run / 'reviews.csv').is_file() else []
    adjudications = read(run / 'adjudications.json') if (run / 'adjudications.json').is_file() else []
    final = finalize_audits(audits, reviews, adjudications=adjudications, minimum_reviewers=2)
    success = sum(r['executable'] for r in records)
    pending = sum(a['executable'] and a['review_status'] not in {'agreed', 'adjudicated'} for a in final)
    preserved = sum(a['executable'] and a['label'] == 'preserved' for a in final)
    summary = dict(variant=VARIANT, N=8, completed=len(records), pending=8-len(records),
                   migration_complete=len(records) == 8, S=success, retry_success_rate=success/8,
                   P=preserved if pending == 0 else None, P_provisional=preserved, intent_pending=pending,
                   crossprobe_executed=False, r1_terminal_results_modified=False,
                   previous_success_retested=False, cross_version_totals_computed=False)
    for name, value in [('records_all.json', records), ('audits_all.json', audits),
                        ('audits_finalized.json', final), ('summary.json', summary), ('progress.json', summary)]:
        atomic(run / name, value)
    return summary


def run_campaign(run_name='r2', resume=False, max_batches=None):
    assert run_name == 'r2', 'This revision is restricted to the separately versioned r2 run'
    cfg = configuration()
    ready = read(ROOT / 'READY.json')
    full.assert_lock(ready['artifact_lock'])
    cs = cases()
    run = ROOT / 'runs' / run_name
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(run / '.coordinator.lock', timeout=0):
        if (run / 'campaign.json').exists():
            assert resume, 'Use explicit --resume for an existing run'
            campaign = read(run / 'campaign.json')
            assert campaign['ready_sha256'] == sha(ROOT / 'READY.json')
            assert campaign['cases'] == cs and campaign['generation'] == cfg['_generation']
        else:
            assert not resume
            atomic(run / 'campaign.json', dict(cases=cs, group='craft_fixed_v2', variant=VARIANT, N=8,
                   ready_sha256=sha(ROOT / 'READY.json'), generation=cfg['_generation'],
                   source_campaign_sha256=sha(OLD / 'campaign.json'),
                   parent_r1_campaign_sha256=sha(V2 / 'runs/r1/campaign.json'),
                   retry_only_previous_failures=True, retry_only_r1_failed_segment_cases=True,
                   r1_terminal_results_modified=False))
        runner.initialize_run_state(run, cs, cfg)
        heartbeat = full.Heartbeat(run)
        heartbeat.start()
        processed = 0
        try:
            for batch, start in enumerate(range(0, 8, cfg['batch_size'])):
                indices = list(range(start, min(start+cfg['batch_size'], 8)))
                if all(full.terminal_valid(run / 't' / f'{i:04d}') for i in indices):
                    continue
                if (run / 'provider_pause.json').exists():
                    break
                full.assert_lock(ready['artifact_lock'])
                heartbeat.batch(batch)
                outcomes = []
                def task(index):
                    heartbeat.task(cs[index]['case_id'], 'craft_fixed_v2', True)
                    try:
                        return runner.one_case(cfg, run, index, cs[index])
                    finally:
                        heartbeat.task(cs[index]['case_id'], 'craft_fixed_v2', False)
                with ThreadPoolExecutor(max_workers=cfg['case_workers']) as pool:
                    for future in as_completed([pool.submit(task, i) for i in indices]):
                        outcomes.append(future.result())
                        summarize(run)
                report = summarize(run)
                atomic(run / 'batches' / f'b{batch:03d}.json', dict(batch=batch, indices=indices, outcomes=outcomes, summary=report))
                event(run, 'batch_complete', batch=batch, completed=report['completed'], S=report['S'])
                processed += 1
                if any(v.startswith('pending') for v in outcomes) or max_batches and processed >= max_batches:
                    break
        finally:
            heartbeat.finish()
        return summarize(run)


# Inherited functions resolve globals in their private module namespace.
runner.configuration, runner.cases, runner.summarize = configuration, cases, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('prepare', 'validate', 'freeze', 'worker', 'offline', 'resume', 'summarize'):
        parser.add_argument('--' + flag, action='store_true')
    for flag in ('case', 'output', 'run', 'mapping-qa'):
        parser.add_argument('--' + flag)
    parser.add_argument('--run-name', default='r2')
    parser.add_argument('--max-batches', type=int)
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
    elif args.validate:
        result = validate()
    elif args.freeze:
        assert args.mapping_qa, '--freeze requires --mapping-qa PATH'
        result = freeze(args.mapping_qa)
    elif args.worker:
        result = worker(args.case, args.output, args.run, args.offline)
        result = dict(case_id=result['case_id'], status=result['status'], offline=args.offline)
    elif args.summarize:
        result = summarize(ROOT / 'runs' / args.run_name)
    else:
        assert not args.offline, '--offline is a validation-worker flag only'
        result = run_campaign(args.run_name, args.resume, args.max_batches)
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result.get('passed') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
