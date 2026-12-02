"""Gated, paired CRAFT/CrossProbe experiment driver. No implicit live requests."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, protocol, read_json, sanitized, sha256, utc_now, write_json

METHODS = ('craft', 'crossprobe')

def code_lock():
    files = sorted((ROOT/'code').glob('*.py')) + sorted((ROOT/'tests').glob('*.py')) + [ROOT/'configs/protocol.json']
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}

def load_phase_cases(phase):
    path = ROOT/'data'/f'{"pilot" if phase == "pilot" else "all"}_materialized.json'
    return read_json(path)

def fixture_matches(case):
    for path_key, hash_key in [('source_code_path','source_sha256'),('inputs_path','inputs_sha256'),
                               ('frozen_case_path','frozen_case_sha256'),('source_inputs_path','source_inputs_sha256')]:
        path=case.get(path_key)
        if not path or not Path(path).is_file() or case.get(hash_key)!=sha256(path):
            return False
    return True

def verify():
    """Verify code and concrete reconstruction artifacts before any comparison."""
    out = ROOT/'results/preparation'
    out.mkdir(parents=True, exist_ok=True)
    cfg = protocol()
    env = dict(os.environ, PYTHONPATH=str(ROOT/'code'), PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(ROOT/'tests'), '-v']
    test = subprocess.run(command, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (out/'offline_tests.log').write_text(sanitized(test.stdout + '\n' + test.stderr), encoding='utf-8')
    checks = {'offline_tests_pass': test.returncode == 0,
              'native_craft_adapter': (ROOT/'code/craft_adapter.py').is_file(),
              'crossprobe_components': (ROOT/'code/crossprobe.py').is_file() and (ROOT/'code/alignment.py').is_file(),
              'main_runtime_matches_protocol': Path(sys.executable).resolve() == Path(cfg['method_python']).resolve()}
    locked = {}
    llm_alignment=cfg.get('crossprobe_mode')=='crossprobe_llm_alignment_manual_audited_v4'
    model_dir=ROOT/cfg['crossprobe_model_dir']
    model_meta=ROOT/cfg['crossprobe_matching_manifest'] if llm_alignment else model_dir/'training_manifest.json'
    paths = [ROOT/'data/input_lock.json', ROOT/'data/all_cases.jsonl', ROOT/'data/pilot_ids.json', ROOT/'data/pilot_materialized.json',
             ROOT/cfg['crossprobe_documentation'], ROOT/cfg['crossprobe_anchors'],
             model_meta,
             ROOT/cfg['crossprobe_alignment'], (ROOT/cfg['crossprobe_alignment']).with_suffix('.meta.json'),
             (ROOT/cfg['crossprobe_alignment']).parent/'quality_review.json']
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.is_file()]
    checks['required_artifacts_exist'] = not missing
    for p in paths:
        if p.is_file():
            locked[str(p.relative_to(ROOT))] = sha256(p)
    if (ROOT/'data/input_lock.json').is_file():
        source_lock=read_json(ROOT/'data/input_lock.json')
        checks['original_snapshots_match'] = all(Path(v['snapshot']).is_file() and sha256(v['snapshot'])==v['sha256'] for v in source_lock['provenance'].values())
        for v in source_lock['provenance'].values():
            if Path(v['snapshot']).is_file(): locked[str(Path(v['snapshot']).relative_to(ROOT))]=sha256(v['snapshot'])
    if llm_alignment and model_meta.is_file():
        m=read_json(model_meta)
        checks['alignment_structural_completion']=bool(m.get('structural_completion')) and m.get('mode')==cfg['crossprobe_mode']
        checks['alignment_docs_and_anchors_match']=m.get('documentation_sha256')==sha256(ROOT/cfg['crossprobe_documentation']) and m.get('anchors_sha256')==sha256(ROOT/cfg['crossprobe_anchors'])
        mm_path=(ROOT/cfg['crossprobe_alignment']).with_suffix('.meta.json')
        mm=read_json(mm_path) if mm_path.exists() else {}
        checks['mapping_matching_lineage_matches']=mm.get('matching_manifest_sha256')==sha256(model_meta) and mm.get('csv_sha256')==sha256(ROOT/cfg['crossprobe_alignment'])
        for rel in m.get('artifact_files',{}):
            p=model_meta.parent/rel
            valid=p.is_file() and sha256(p)==m['artifact_files'][rel]
            checks['matching_artifact_'+rel]=valid
            if valid: locked[str(p.relative_to(ROOT))]=sha256(p)
    elif model_meta.is_file():
        m = read_json(model_meta)
        checkpoint_files=m.get('checkpoint_files') or {'projection.pt':m.get('checkpoint_sha256')}
        checkpoint_ok=bool(checkpoint_files)
        for name, expected in checkpoint_files.items():
            path=(model_dir/name).resolve()
            valid=path.is_relative_to(model_dir.resolve()) and path.is_file() and expected==sha256(path)
            checkpoint_ok=checkpoint_ok and valid
            if valid: locked[str(path.relative_to(ROOT))]=expected
        checks['alignment_actually_trained'] = bool(m.get('trained')) and checkpoint_ok
        checks['alignment_docs_and_anchors_match'] = m.get('documentation_sha256') == sha256(ROOT/cfg['crossprobe_documentation']) and m.get('anchors_sha256') == sha256(ROOT/cfg['crossprobe_anchors'])
        mapping_meta=(ROOT/cfg['crossprobe_alignment']).with_suffix('.meta.json')
        if mapping_meta.is_file():
            mm=read_json(mapping_meta)
            checks['mapping_training_lineage_matches'] = mm.get('training_manifest_sha256')==sha256(model_meta) and mm.get('csv_sha256')==sha256(ROOT/cfg['crossprobe_alignment']) and mm.get('documentation_sha256')==m.get('documentation_sha256') and mm.get('anchors_sha256')==m.get('anchors_sha256')
    else:
        checks['alignment_actually_trained'] = False
    quality_path=(ROOT/cfg['crossprobe_alignment']).parent/'quality_review.json'
    if quality_path.is_file():
        quality=read_json(quality_path)
        manifest_hash_key='matching_manifest_sha256' if llm_alignment else 'training_manifest_sha256'
        checks['alignment_semantic_quality_review'] = bool(quality.get('passed')) and quality.get('mapping_sha256') == sha256(ROOT/cfg['crossprobe_alignment']) and quality.get('documentation_sha256')==sha256(ROOT/cfg['crossprobe_documentation']) and quality.get(manifest_hash_key)==sha256(model_meta)
    else:
        checks['alignment_semantic_quality_review'] = False
    if (ROOT/'data/pilot_materialized.json').is_file():
        cases = load_phase_cases('pilot')
        eligible = [c for c in cases if c.get('source_preflight',{}).get('status') == 'eligible']
        checks['pilot_source_preflight_completed'] = all(c.get('source_preflight',{}).get('status') != 'not_run' for c in cases)
        checks['pilot_has_source_eligible_cases'] = len(eligible) == cfg['pilot_size']
        checks['source_input_hashes_match'] = all(fixture_matches(c) for c in eligible)
    independent = ROOT/'results/preparation/independent_implementation_review.json'
    checks['independent_review_completed'] = independent.is_file() and not read_json(independent).get('unresolved_blockers', ['review_pending'])
    stamp = {'created_utc': utc_now(), 'implementation_complete': all(checks.values()),
             'checks': checks, 'missing_artifacts': missing, 'code_lock': code_lock(), 'artifact_lock': locked,
             'test_command': command, 'test_returncode': test.returncode,
             'live_comparison_requests_made_by_verification': 0}
    write_json(out/'implementation_verification.json', stamp)
    print(json.dumps({'implementation_complete':stamp['implementation_complete'],
                      'failed_checks':[k for k,v in checks.items() if not v],
                      'missing_artifacts':missing,'offline_test_returncode':test.returncode,
                      'locked_artifacts':len(locked),'report':str(out/'implementation_verification.json')}, ensure_ascii=False, indent=2))
    return 0 if stamp['implementation_complete'] else 2

def require_verification():
    stamp = read_json(ROOT/'results/preparation/implementation_verification.json')
    if not stamp.get('implementation_complete') or stamp['code_lock'] != code_lock():
        raise RuntimeError('Implementation gate not passed or code/config changed; run --phase verify')
    for p, digest in stamp['artifact_lock'].items():
        if not (ROOT/p).is_file() or sha256(ROOT/p) != digest:
            raise RuntimeError('Prerequisite artifact changed after verification: '+p)
    return stamp

def intent_contract(case):
    # Source data only; in particular never expose CRAFT's target mapping to CP.
    from intent import build_source_intent_contract
    return build_source_intent_contract(case)

def worker(case_path, method, out):
    """One method task in a bounded child; the independent target child gets no key."""
    from qwen_client import QwenClient, QwenRequestError
    cfg = protocol()
    case = read_json(case_path)
    out = Path(out)
    client = QwenClient(cfg, out/'requests',
                        max_http_attempts=min(14,int(os.environ.get('EXPERIMENT_REMAINING_HTTP','14'))),
                        max_accounted_tokens=min(1000000,int(os.environ.get('EXPERIMENT_REMAINING_TOKENS','1000000'))))
    docs_path = ROOT/cfg['crossprobe_documentation']
    if method == 'craft':
        from craft_adapter import CraftAdapter
        docs = read_json(docs_path)['apis']
        lookup = {name: value['doc'] for name,value in docs.items()}
        result = CraftAdapter(client, model=cfg['model'], output_root=out/'method_artifacts', documents=lookup,
                              temperature=cfg['temperature'], max_tokens=cfg['max_output_tokens'],
                              repair_rounds=cfg['repair_bound'], fuzz_rounds=cfg['fuzzing_bound']).run(case)
        result['method_target_api'] = case.get('pytorch_api')
    else:
        from crossprobe import CrossProbeAdapter
        if cfg.get('crossprobe_mode')=='crossprobe_llm_alignment_manual_audited_v4':
            from alignment_llm import CrossProbeLLMAlignmentAdapter
            CrossProbeAdapter=CrossProbeLLMAlignmentAdapter
        adapter = CrossProbeAdapter.from_csv(ROOT/cfg['crossprobe_alignment'], documentation=docs_path)
        source = Path(case['source_code_path']).read_text(encoding='utf-8')
        try:
            result = adapter.generate(source, client, model=cfg['model'],temperature=cfg['temperature'],
                                      max_tokens=cfg['max_output_tokens'], intent=intent_contract(case), core_api=case['tf_api'])
        except QwenRequestError as exc:
            result = {'status':'request_failed','code':None,'infrastructure_error':{'type':type(exc).__name__,'message':str(exc)}}
        result.update(case_id=case['case_id'], method='crossprobe', target_code_path=None)
        if result.get('code'):
            p = out/'generated_target.py'
            p.write_text(result['code'], encoding='utf-8')
            result['target_code_path'] = str(p)
        result['method_target_api'] = adapter.mapping.get(case['tf_api'],{}).get('pytorch_api')
    result['accounting'] = client.accounting()
    write_json(out/'method_result.json', sanitized(result))

def summarize(directory):
    from intent import finalize_audits, read_review_csv, summarize_metrics
    directory = Path(directory)
    manifest = read_json(directory/'campaign.json')
    records = [read_json(directory/'tasks'/c/m/'record.json') for c in manifest['case_ids'] for m in METHODS if (directory/'tasks'/c/m/'record.json').is_file()]
    if len(records) != len(manifest['case_ids'])*2:
        raise RuntimeError('Incomplete paired campaign: cannot calculate final metrics')
    audits = [read_json(directory/'tasks'/r['case_id']/r['method']/'audit.json') for r in records]
    review_path = directory/'reviews.csv'
    reviews = read_review_csv(review_path) if review_path.is_file() else []
    adjudication_path = directory/'adjudications.json'
    adjudications = read_json(adjudication_path) if adjudication_path.is_file() else []
    finalized = finalize_audits(audits, reviews, minimum_reviewers=2,adjudications=adjudications)
    metrics = summarize_metrics(records, finalized, expected_case_ids=manifest['case_ids'])
    for value in metrics.values():
        value['migration_success_rate_percent'] = 100*value['migration_success_rate'] if value['migration_success_rate'] is not None else None
        if not value['intent_review_complete']:
            value['P_provisional'] = value['P']
            value['P'] = None
            value['intent_preserving_executable_rate'] = None
    result = {'created_utc': utc_now(), 'phase': manifest['phase'], 'metrics': metrics,
              'meaning': 'P is provisional until intent_review_complete is true; unknown/pending are not preserved.'}
    write_json(directory/'audits_finalized.json', finalized)
    write_json(directory/'summary.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result

def run_campaign(phase, run_name):
    from execution import execute_target, _terminate_tree, child_environment
    from intent import build_audit_record, export_audit_csv
    stamp = require_verification()
    cfg = protocol()
    if phase == 'full':
        pilot_gate = read_json(ROOT/'results/pilot_gate.json')
        if not pilot_gate.get('passed') or pilot_gate.get('code_lock') != code_lock():
            raise RuntimeError('Full campaign requires a passed pilot gate for current code/config')
    # Credential must be present before writing a campaign as started.
    if not os.environ.get(cfg['key_environment']):
        raise RuntimeError('Missing experiment-specific API key environment variable')
    rows = load_phase_cases(phase)
    cases = [c for c in rows if c.get('source_preflight',{}).get('status') == 'eligible']
    if not cases or not all(fixture_matches(c) for c in cases):
        raise RuntimeError('Missing source cohort or frozen source/input hash mismatch')
    if phase=='full':
        from prepare_data import read_cases
        if {c['case_id'] for c in rows}!={c['case_id'] for c in read_cases()}:
            raise RuntimeError('Full source preflight must account for all original seed IDs')
        if any(c.get('source_preflight',{}).get('status')=='not_run' for c in rows):
            raise RuntimeError('Full source preflight is incomplete')
    directory = ROOT/'results'/run_name
    if directory.exists():
        raise FileExistsError('Campaign directories are immutable; choose a fresh --run-name')
    directory.mkdir(parents=True)
    write_json(directory/'excluded_source.json', [c for c in rows if c not in cases])
    write_json(directory/'source_intent_contracts.json', {c['case_id']:intent_contract(c) for c in cases})
    write_json(directory/'campaign.json', {'phase':phase,'created_utc':utc_now(),'case_ids':[c['case_id'] for c in cases],
               'protocol':cfg,'code_lock':code_lock(),'verification':stamp,
               'source_preflight_manifest_sha256':sha256(ROOT/'data'/f'{"pilot" if phase=="pilot" else "all"}_materialized.json')})
    audits = []
    http_limit = cfg['pilot_max_http_attempts'] if phase=='pilot' else len(cases)*14*2
    token_limit = cfg['pilot_max_accounted_tokens'] if phase=='pilot' else len(cases)*1000000*2
    for i, case in enumerate(cases):
        order = METHODS if i % 2 == 0 else tuple(reversed(METHODS))
        for method in order:
            out = directory/'tasks'/case['case_id']/method
            out.mkdir(parents=True)
            write_json(out/'case.json', case)
            command = [sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--worker',method,
                       '--case',str(out/'case.json'),'--output',str(out)]
            started = time.monotonic()
            previous_requests = [read_json(p) for p in (directory/'tasks').glob('**/requests/*.json')]
            remaining_http = http_limit-len(previous_requests)
            remaining_tokens = token_limit-sum(r['reserved_accounted_tokens'] for r in previous_requests)
            worker_env = child_environment(case['seed'], {'TF_ENABLE_ONEDNN_OPTS':'0',
                                'PYTHONDONTWRITEBYTECODE':'1','EXPERIMENT_REMAINING_HTTP':str(max(0,remaining_http)),
                                'EXPERIMENT_REMAINING_TOKENS':str(max(0,remaining_tokens))})
            worker_env[cfg['key_environment']] = os.environ[cfg['key_environment']]
            for name in ('HTTP_PROXY','HTTPS_PROXY','NO_PROXY','http_proxy','https_proxy','no_proxy','SSL_CERT_FILE','SSL_CERT_DIR','REQUESTS_CA_BUNDLE'):
                if name in os.environ:
                    worker_env[name]=os.environ[name]
            with (out/'worker_stdout.log').open('w',encoding='utf-8') as stdout, (out/'worker_stderr.log').open('w',encoding='utf-8') as stderr:
                proc = subprocess.Popen(command, stdout=stdout,stderr=stderr,cwd=ROOT,env=worker_env)
                try:
                    proc.wait(timeout=720)
                    timed_out = False
                except subprocess.TimeoutExpired:
                    _terminate_tree(proc)
                    timed_out = True
            result_path = out/'method_result.json'
            method_result = read_json(result_path) if result_path.is_file() else {'status':'method_worker_timeout' if timed_out else 'method_worker_error'}
            target = method_result.get('target_code_path')
            execution = {'executable':False,'reason':method_result['status']}
            if target:
                execution = execute_target(Path(target).read_text(encoding='utf-8'),out/'execution',python_executable=sys.executable,
                                           timeout_seconds=cfg['execution_timeout_seconds'],seed=case['seed'],expected_api=method_result.get('method_target_api'))
            record = {'case_id':case['case_id'],'method':method,'status':method_result['status'],
                      'executable':execution['executable'],'execution':execution,'method_result_path':str(result_path),
                      'target_code_path':target,'elapsed_seconds':time.monotonic()-started}
            write_json(out/'record.json',record)
            audit = build_audit_record(case,method,execution,target)
            write_json(out/'audit.json',audit)
            audits.append(audit)
            print(json.dumps({'completed_case':i+1,'total_cases':len(cases),'method':method,'status':record['status'],'executable':record['executable']}),flush=True)
            # A worker/harness or request infrastructure failure invalidates the campaign;
            # never silently turn it into evidence that one method is worse.
            if method_result['status'] in ('method_worker_timeout','method_worker_error','request_failed','blocked_missing_documentation','blocked_export_failure'):
                write_json(directory/'blocked.json',{'case_id':case['case_id'],'method':method,'status':method_result['status'],'resume_policy':'new complete paired pilot after engineering correction'})
                raise RuntimeError('Campaign blocked by unresolved infrastructure/method completeness failure')
    export_audit_csv(audits,directory/'reviews_template.csv',blind=False)
    summarize(directory)

def verify_pilot(run_name):
    require_verification()
    directory=ROOT/'results'/run_name
    summary=summarize(directory)
    campaign=read_json(directory/'campaign.json')
    rows=[read_json(directory/'tasks'/cid/m/'record.json') for cid in campaign['case_ids'] for m in METHODS]
    checks={'phase_is_pilot':campaign['phase']=='pilot',
            'code_and_config_unchanged':campaign['code_lock']==code_lock(),
            'complete_paired_terminal_records':len(rows)==len(campaign['case_ids'])*2,
            'all_executable_intents_reviewed':all(v['intent_review_complete'] for v in summary['metrics'].values()),
            'no_unresolved_campaign_blocker':not (directory/'blocked.json').exists()}
    gate={'created_utc':utc_now(),'passed':all(checks.values()),'checks':checks,'pilot_run':run_name,
          'summary_sha256':sha256(directory/'summary.json'),'code_lock':code_lock()}
    write_json(ROOT/'results/pilot_gate.json',gate)
    print(json.dumps(gate,ensure_ascii=False,indent=2))
    return 0 if gate['passed'] else 2

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['verify','pilot','full','summarize','verify-pilot','status'])
    p.add_argument('--run-name',default='pilot_20261116_v1')
    p.add_argument('--worker',choices=METHODS)
    p.add_argument('--case')
    p.add_argument('--output')
    args=p.parse_args()
    if args.worker:
        worker(args.case,args.worker,args.output)
        return 0
    if args.phase=='verify': return verify()
    if args.phase=='verify-pilot': return verify_pilot(args.run_name)
    if args.phase in ('pilot','full'): run_campaign(args.phase,args.run_name)
    elif args.phase=='summarize': summarize(ROOT/'results'/args.run_name)
    elif args.phase=='status':
        for path in sorted((ROOT/'results').glob('**/implementation_verification.json')):
            print(json.dumps(read_json(path),ensure_ascii=False,indent=2))
    else: p.error('--phase or --worker is required')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
