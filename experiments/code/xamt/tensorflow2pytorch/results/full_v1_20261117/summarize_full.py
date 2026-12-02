"""Read-only method accounting; optional snapshot of external CRAFT results."""
from collections import Counter
import json
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'code'))
from checkpoint_store import atomic_json,digest,load,utc_now
from craft_reuse import metrics,source_only
from run_full import source_identity

def main():
    campaign=load(OUT/'campaign.json');ids=campaign['case_ids']
    terminals=[load(OUT/'tasks'/cid/'terminal.json') for cid in ids]
    records=[r['record'] for r in terminals]
    if len({r['case_id'] for r in records})!=len(ids):raise ValueError('Duplicate or missing full case IDs')
    audits=load(OUT/'audits_finalized.json') if (OUT/'audits_finalized.json').exists() else [r['audit'] for r in terminals if r.get('audit')]
    result={'created_utc':utc_now(),'N':len(ids),'source_universe_N':1053,'source_excluded_N':248,
        'XAMT':metrics(records,audits,ids),'reused_pilot_cases':sum(bool(r.get('reused_pilot')) for r in records),
        'new_processed_cases':sum(not r.get('reused_pilot',False) for r in records),
        'native_target_executions_new':sum(bool(r.get('native_execution_in_full')) for r in records),
        'status_counts':dict(Counter(r['status'] for r in records)),'CRAFT_executed':False}
    external=ROOT.parents[1]/'craft_vs_crossprobe/tensorflow2pytorch/full3_20261117'
    source=load(external/'data/all_materialized.json');external_cases={c['case_id']:c for c in source}
    local_cases={c['case_id']:c for c in load(ROOT/'data/eligible_cases.source_only.json')}
    for cid in ids:
        if source_identity(external_cases[cid])!=source_identity(local_cases[cid]):raise ValueError('External CRAFT source differs: '+cid)
    source_records=external/'results/f1/records_all.json';source_audits=external/'results/f1/audits_finalized.json'
    selected_records=[r for r in load(source_records) if r.get('method')=='craft_completed_map' and r.get('terminal')]
    selected_audits=[a for a in load(source_audits) if a.get('method')=='craft_completed_map']
    if {r['case_id'] for r in selected_records}==set(ids):
        atomic_json(OUT/'external_CRAFT_snapshot/records.json',selected_records)
        atomic_json(OUT/'external_CRAFT_snapshot/audits.json',selected_audits)
        result['CRAFT_read_only']=metrics(selected_records,selected_audits,ids)
        result['CRAFT_snapshot']={'source_records':str(source_records),'source_audits':str(source_audits),
            'snapshot_utc':utc_now(),'records_snapshot_sha256':digest(OUT/'external_CRAFT_snapshot/records.json'),
            'audits_snapshot_sha256':digest(OUT/'external_CRAFT_snapshot/audits.json'),
            'source_records_sha256':digest(source_records),'source_audits_sha256':digest(source_audits),
            'shared_source_identity_verified':True}
    else:result['CRAFT_read_only']={'state':'awaiting_complete_compatible_external_execution_records'}
    if (OUT/'intent_review_progress.json').exists():result['intent_review_accounting']=load(OUT/'intent_review_progress.json')
    atomic_json(OUT/'summary.json',result)
    compact={k:v for k,v in result.items() if k in {'N','reused_pilot_cases','new_processed_cases','status_counts'}}
    compact.update({name:{k:v for k,v in result[name].items() if k!='preserved_case_ids'} for name in ['XAMT','CRAFT_read_only']})
    print(json.dumps(compact,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
