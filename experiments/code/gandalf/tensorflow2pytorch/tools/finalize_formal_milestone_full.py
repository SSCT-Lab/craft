"""Mark M5 complete only from verified formal data; does not start M6 or any model calls."""
from __future__ import annotations
from datetime import datetime,timezone,timedelta
import re
from fixed_common import BASE,EXPERIMENT,read,write,sha
from formal_campaign_v2_full import ROOT,CONFIG,verify_config


def main():
    verify_config();s=read(ROOT/'summary.json');done=read(ROOT/'completed.json')
    assert s['all_checks_pass'] and done['summary_sha256']==sha(ROOT/'summary.json') and s['terminal_rows']==900
    now=datetime.now(timezone(timedelta(hours=8))).isoformat();state=s['ledger']
    p=read(BASE/'configs/protocol.json')
    p.update(updated_at=now,stage='M5_V2_completed_M6_pending',execution_ready=True,formal_execution_ready=True,
             formal_results='results/fixed_formal_v2_full_20261107/summary.json',formal_report='docs/M5_FORMAL_REPORT_FINAL_20261107.md')
    progress=p['execution_progress'];progress.update(gandalf_runs_completed=13,craft_tf_pt_runs_completed=13,main_runs_completed=20,
        fixed_suite_method_runs_completed=26,fixed_suite_main_runs_completed=20,fixed_suite_formal_terminal_rows=900,
        fixed_suite_formal_saved_attempts=s['framework_attempts'],fixed_suite_formal_llm_requests=state['requests'],
        fixed_suite_formal_known_tokens=state['known_tokens'],fixed_suite_formal_unknown_usage_requests=state['unknown_usage_requests'],
        model_availability_probe_requests=1,new_llm_requests=30+s['total_billing_ledger']['requests']+1,
        combined_V1_V2_requests=s['combined_V1_V2_requests'],combined_V1_V2_accounted_tokens=s['combined_V1_V2_accounted_tokens'],
        superseded_formal_v1_completed_runs=10,superseded_formal_v1_terminal_rows=477,
        budget_censored_V2_old_group_cost=s['budget_censored_V2_group_cost'],
        new_llm_requests_scope='TF/PT M4 engineering + all billed M5 requests deduplicated by origin + one availability probe; sandbox-blocked attempt separate')
    p['budget']['formal_accounting_amendment']='configs/formal_accounting_amendment_20261107.json'
    p['budget']['formal_configuration']='configs/formal_protocol_v2_20261107.json'
    p['budget']['M5_combined_accounted_token_cap']=3000000
    p['budget']['M5_combined_request_cap']=1350
    p['coverage'].update(formal_replays_verified=s['framework_attempts'],formal_replays_all_match=True,formal_replay_runs=20,
                         formal_replay_stage='completed',structured_output_elements_persisted=True)
    p['blocking_gates']=['M6: freeze run/API-level statistical treatment and produce descriptive/inferential tables without treating 900 rows as independent tasks',
                         'M6: review interface/mapping constraints and distinguish conversion symptoms from framework defects']
    p['measurement_limitations']=['fixed-mapping single-operator stateless FP32 CPU component domain','28 Python files; native C++/CUDA unmeasured',
        'controller CPU measured within each run, worker CPU through stop checkpoint; desktop wall subject to external scheduling noise',
        'dated provider model identifier, no model weights hash; identical tasks replayed across ten processes',
        'missing request usage conservatively reserved; public-price estimate is not an invoice']
    write(BASE/'configs/protocol.json',p)
    m=read(BASE/'configs/milestones.json');m.update(updated_at=now,current_milestone='M6',last_completed_milestone='M5',stop_point='M5 formal paired campaign completed; M6 not executed')
    for row in m['milestones']:
        if row['id']=='M5':
            row.update(status='completed',outputs=['configs/formal_protocol_v2_20261107.json','docs/M5_PREREGISTRATION_V2_20261107.md','docs/M5_FORMAL_REPORT_FINAL_20261107.md',
              'docs/M5_V2_INTERPRETATION_LIMITS.md','docs/M5_ACCOUNTING_AMENDMENT_20261107.md','configs/formal_accounting_amendment_20261107.json',
              'results/fixed_formal_v2_full_20261107/summary.json','results/fixed_formal_v2_full_20261107/case_results.json',
              'results/fixed_formal_v2_full_20261107/failure_catalog.json','results/fixed_formal_v2_full_20261107/integrity.json',
              'results/fixed_formal_v2_full_20261107/paired_outcomes.json','results/fixed_formal_v2_full_20261107/coverage_completed.json'],
              evidence=['results/formal_v2_preparation_20261107/acceptance.json','results/formal_v2_preparation_20261107/contract_acceptance.json',
                        'results/formal_v2_preparation_20261107/coverage_acceptance.json','results/fixed_formal_v2_full_20261107/completed.json'],
              actual_scale={'cases_per_run':45,'operators':23,'method_runs':20,'terminal_rows':900,'attempts_replayed':s['framework_attempts'],'llm_requests':state['requests'],'known_tokens':state['known_tokens'],'unknown_usage_requests':state['unknown_usage_requests']})
            row.pop('completed_substeps',None)
    write(BASE/'configs/milestones.json',m)
    checks={'M0_to_M5_completed':all(row['status']=='completed' for row in m['milestones'] if row['id']!='M6'),
            'M6_pending':next(r for r in m['milestones'] if r['id']=='M6')['status']=='pending',
            'formal_M4_not_pooled':not s['M4_results_pooled'],'all_formal_integrity_pass':s['all_checks_pass'],
            'all_completed_outputs_exist':all((BASE/name).exists() for row in m['milestones'] if row['status']=='completed' for name in row['outputs']),
            '20_runs_900_rows':s['method_runs']==20 and s['terminal_rows']==900,
            'final_report_exists':(BASE/'docs/M5_FORMAL_REPORT_FINAL_20261107.md').exists()}
    documents=[BASE/'docs/M5_PREREGISTRATION_V2_20261107.md',BASE/'docs/M5_ACCOUNTING_AMENDMENT_20261107.md',BASE/'docs/M5_V2_INTERPRETATION_LIMITS.md',BASE/'docs/M5_FORMAL_REPORT_FINAL_20261107.md']
    missing=[]
    for path in documents:
        for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',path.read_text('utf-8')):
            if '://' in link or link.startswith('#'):continue
            if not (path.parent/link.split('#')[0]).resolve().exists():missing.append((str(path),link))
    checks['formal_document_links_exist']=not missing
    report={'passed':all(checks.values()),'checks':checks,'missing_links':missing,'M5_data_integrity_checks':len(s['checks']),
            'formal_protocol_sha256':sha(CONFIG),'summary_sha256':sha(ROOT/'summary.json'),'updated_at':now,'new_llm_requests':0,'stop_point':'M5 completed; M6 pending'}
    write(ROOT/'milestone_verification.json',report)
    assert report['passed'],checks
    print({'M5_complete':True,'M6_pending':True,'data_integrity_checks':len(s['checks']),'milestone_checks':len(checks)},flush=True)


if __name__=='__main__':main()
