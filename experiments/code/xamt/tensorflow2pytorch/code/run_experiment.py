"""Preparation and future XAMT-only execution; there is no CRAFT run path."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def dump(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def implementation_lock():
    return {str(p.relative_to(ROOT)):sha(p) for directory in ['code','tests','configs','tools'] for p in sorted((ROOT/directory).glob('*')) if p.suffix in {'.py','.json'} and p.name!='authorization.json'}

def artifact_lock():
    paths=['data_public_docs.snapshot.json','data/xamt_matching.json','data/xamt_matching_audit.json',
           'data/sbert_embeddings.json','data/craft_reuse/records.json','data/craft_reuse/audits.json','data/pilot_cases.json',
           'data/eligible_cases.source_only.json','data/source_exclusions.json','models/all-MiniLM-L6-v2/download_manifest.json']
    model=ROOT/'models/all-MiniLM-L6-v2'
    paths += ['models/all-MiniLM-L6-v2/'+row['path'] for row in read(model/'download_manifest.json')['files']]
    return {p:sha(ROOT/p) for p in paths}

def assert_authorized(phase):
    if not read(ROOT/'configs/authorization.json').get(phase):
        raise PermissionError(f'{phase} disabled: user requested preparation only; later explicit confirmation required')
    readiness=read(ROOT/'validation/readiness.json')
    if not readiness.get('pilot_ready') or readiness['implementation_lock']!=implementation_lock():
        raise RuntimeError('Implementation changed or preparation not verified')
    if readiness.get('artifact_lock')!=artifact_lock():
        raise RuntimeError('Source/matching/model artifacts changed after verification')
    from craft_reuse import validate_reuse
    reuse=validate_reuse(ROOT)
    if phase=='full':
        gate=read(ROOT/'validation/pilot_gate.json')
        if not gate.get('passed') or gate.get('implementation_lock')!=implementation_lock() or gate.get('artifact_lock')!=artifact_lock() or not reuse.get('full_comparison_ready'):
            raise RuntimeError('Full run requires audited pilot and compatible complete CRAFT records')

def run_xamt(phase,run_name):
    assert_authorized(phase)  # Must run before selecting source cases or creating outputs.
    from execution import execute_target
    from intent import build_audit_record,export_audit_csv
    from xamt_adapter import render_target,UnsupportedAdaptation
    cases=read(ROOT/('data/pilot_cases.json' if phase=='pilot' else 'data/eligible_cases.source_only.json'))
    mapping=read(ROOT/'data/xamt_matching.json')['mapping']
    config=read(ROOT/'configs/protocol.json')
    if not run_name or Path(run_name).name!=run_name or run_name in {'.','..'}:
        raise ValueError('A new simple run name is required')
    out=ROOT/'results'/run_name
    out.mkdir(parents=True,exist_ok=False)
    records=[]; audits=[]
    code_hashes=implementation_lock(); data_hashes=artifact_lock()
    snapshots=[]
    for relative in list(code_hashes)+['data/xamt_matching.json','data/xamt_matching_audit.json','data/pilot_cases.json','data/craft_reuse/records.json','data/craft_reuse/audits.json']:
        source=ROOT/relative; target=out/'snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        snapshots.append({'path':relative,'sha256':sha(target)})
    dump(out/'campaign.json',{'phase':phase,'case_ids':[c['case_id'] for c in cases],
                             'protocol':config,'implementation_lock':code_hashes,'artifact_lock':data_hashes,
                             'snapshot_files':snapshots,'craft_executed':False})
    dump(out/'run_state.json',{'state':'running','expected_count':len(cases)})
    for case in cases:
        task=out/'tasks'/case['case_id']; task.mkdir(parents=True)
        choices=mapping.get(case['tf_api'],[])
        record={'case_id':case['case_id'],'method':'xamt','executable':False,'status':'no_match'}
        if choices:
            choice=choices[0]  # Frozen ranking, never choose by migration output or P.
            dump(task/'matching.json',choice)
            reference=choice['reference']
            try:
                code=render_target(case,reference,choice['canonical_parameter_alignment'])
                execution=execute_target(code,task/'execution',python_executable=config['method_python'],
                                         timeout_seconds=config['execution_timeout_seconds'],seed=case['seed'],
                                         expected_api=None if reference.get('kind')=='class' else choice['target_api'])
                record.update(status='completed',execution=execution,executable=execution['executable'])
                audit=build_audit_record(case,'xamt',execution)
                audit['method_target_api']=choice['target_api']
                audits.append(audit)
            except UnsupportedAdaptation as exc:
                record.update(status='unsupported_binding',reason=str(exc))
        dump(task/'record.json',record); records.append(record)
        dump(out/'records.json',records)
    dump(out/'audits_pending.json',audits)
    export_audit_csv(audits,out/'reviews_template.csv')
    dump(out/'execution_counts.json',{'N':len(cases),'S':sum(r['executable'] for r in records),'P':None,'intent_review_pending':True,'craft_executed':False})
    dump(out/'run_state.json',{'state':'completed','record_count':len(records)})

def summarize(run_name):
    from intent import finalize_audits,read_review_csv,summarize_metrics
    out=ROOT/'results'/run_name
    if read(out/'run_state.json').get('state')!='completed':
        raise RuntimeError('Interrupted/incomplete campaign cannot yield a success rate')
    campaign=read(out/'campaign.json')
    if campaign['implementation_lock']!=implementation_lock() or campaign['artifact_lock']!=artifact_lock():
        raise RuntimeError('Campaign artifacts/code differ; old evidence cannot authorize a changed implementation')
    records=read(out/'records.json')
    adjudications=read(out/'adjudications.json') if (out/'adjudications.json').exists() else None
    audits=finalize_audits(read(out/'audits_pending.json'),read_review_csv(out/'reviews.csv'),adjudications=adjudications,minimum_reviewers=2)
    dump(out/'audits_finalized.json',audits)
    manifest=read(ROOT/'data/craft_reuse_manifest.json')
    if campaign['phase']=='full' and not manifest['full_comparison_ready']:
        raise RuntimeError('Compatible full CRAFT evidence is incomplete')
    full=campaign['phase']=='full'
    craft_records=read(manifest['paths']['full_records' if full else 'records'])
    craft_audits=read(manifest['paths']['full_audits' if full else 'audits'])
    if {r['case_id'] for r in craft_records}!=set(campaign['case_ids']):
        raise RuntimeError('Reused CRAFT denominator does not equal XAMT campaign')
    metrics=summarize_metrics(records+craft_records,audits+craft_audits,expected_case_ids=campaign['case_ids'])
    for value in metrics.values():
        if not value['intent_review_complete']:
            value['P_confirmed_lower_bound']=value['P']; value['P']=None
    dump(out/'summary.json',{'metrics':metrics,'craft_reused_manifest_sha256':sha(ROOT/'data/craft_reuse_manifest.json'),'note':'P is final only when all executable XAMT tasks have independent completed reviews'})
    passed=metrics.get('xamt',{}).get('intent_review_complete',False)
    if campaign['phase']=='pilot':
        dump(ROOT/'validation/pilot_gate.json',{'passed':passed,'run_name':run_name,'implementation_lock':campaign['implementation_lock'],'artifact_lock':campaign['artifact_lock'],'review_complete':passed})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','verify','pilot','full','summarize'])
    parser.add_argument('--run-name',default='')
    args=parser.parse_args()
    if args.phase=='prepare':
        from craft_reuse import prepare_import
        print(json.dumps(prepare_import(ROOT),ensure_ascii=False,default=str)[:500])
    elif args.phase=='verify':
        result=subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'tools/verify_preparation.py')])
        raise SystemExit(result.returncode)
    elif args.phase=='summarize': summarize(args.run_name)
    else: run_xamt(args.phase,args.run_name)

if __name__=='__main__': main()
