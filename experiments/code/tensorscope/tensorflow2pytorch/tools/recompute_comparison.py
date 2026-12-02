"""Recompute selected-reference comparison; no method/target/model execution."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from common import read_json,write_json,sha256,utc_now
from intent import summarize_metrics
from craft_reuse import validate_reuse


def recompute(run_name):
    if Path(run_name).name!=run_name or run_name in {'.','..'}:raise ValueError('Invalid run name')
    run=ROOT/'results'/run_name
    validate_reuse(ROOT)  # Original source/campaign import remains immutable.
    selection=read_json(ROOT/'configs/comparison_reference.json')
    manifest=read_json(selection['manifest_path'])
    for row in manifest['copied_files']:
        if sha256(row['snapshot_path'])!=row['sha256']:raise ValueError('Selected CRAFT evidence changed')
    for path,expected in manifest['derived_file_hashes'].items():
        if sha256(path)!=expected:raise ValueError('Selected CRAFT normalized records changed')
    craft=read_json(manifest['paths']['records']); craft_audits=read_json(manifest['paths']['audits'])
    ts=read_json(run/'records.json'); ts_audits=read_json(run/'audits_finalized.json')
    ids=read_json(run/'campaign.json')['case_ids']
    for records in [craft,ts,craft_audits,ts_audits]:
        if len(records)!=len(ids) or {r['case_id'] for r in records}!=set(ids):raise ValueError('Case set mismatch')
    if any(r.get('method')!='craft' for r in craft+craft_audits):raise ValueError('Incorrect CRAFT method normalization')
    if any(r.get('method')!='tensorscope' for r in ts+ts_audits):raise ValueError('Incorrect TensorScope method')
    old=read_json(run/'summary.json')
    history=run/'comparison_history/original_craft'
    if not history.exists():
        history.mkdir(parents=True)
        for name in ['summary.json','PILOT_REPORT.md','per_case_metrics.csv','report_provenance.json']:
            if (run/name).is_file():shutil.copy2(run/name,history/name)
    metrics=summarize_metrics(craft+ts,craft_audits+ts_audits,expected_case_ids=ids)
    for item in metrics.values():item['P_final']=item['P'] if item['intent_review_complete'] else None
    if metrics['tensorscope']!=old['metrics']['tensorscope']:raise ValueError('TensorScope results must stay unchanged')
    reference={**selection,'records_path':manifest['paths']['records'],'audits_path':manifest['paths']['audits'],
               'manifest_sha256':sha256(selection['manifest_path'])}
    result={'metrics':metrics,'craft_reference':reference,'craft_reexecuted':False,'tensorscope_reexecuted':False,
            'comparison_complete':all(m['intent_review_complete'] for m in metrics.values())}
    write_json(run/'summary.json',result)
    # Keep execution's original protocol/code lock and acceptance evidence intact.
    campaign=read_json(run/'campaign.json');campaign['comparison_reference']=reference
    write_json(run/'campaign.json',campaign)
    revision={'date':utc_now(),'reason':'User selected CRAFT mapping-completed version as main reference',
              'old_comparison_summary_sha256':sha256(history/'summary.json'),
              'new_comparison_summary_sha256':sha256(run/'summary.json'),
              'craft_reference':reference,'execution_protocol_unchanged':True,
              'tensorscope_records_sha256':sha256(run/'records.json'),
              'tensorscope_audits_sha256':sha256(run/'audits_finalized.json'),
              'craft_reexecuted':False,'tensorscope_reexecuted':False,'model_requests':0}
    write_json(run/'comparison_revision.json',revision)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-name',required=True)
    result=recompute(p.parse_args().run_name)
    print(json.dumps({'metrics':{k:{key:v[key] for key in ['N','S','migration_success_rate','P_final']} for k,v in result['metrics'].items()},'methods_reexecuted':False},ensure_ascii=False))
