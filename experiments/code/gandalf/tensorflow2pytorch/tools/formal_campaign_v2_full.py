"""Accounting-only continuation: retain every uncensored pair, repeat every censored pair.

Original V2 SUT, prompt, source/input locks, oracle, model and per-case limits are untouched.
The sidecar amendment changes only the engineering billing guard and records all costs.
"""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import shutil
import formal_campaign_v2 as engine
from fixed_common import BASE,read,write,sha

OLD_ROOT=engine.ROOT
ROOT=BASE/'results/fixed_formal_v2_full_20261107'
PREP=engine.PREP
CONFIG=engine.CONFIG
AMENDMENT=BASE/'configs/formal_accounting_amendment_20261107.json'
_base_verify=engine.verify_config


def sum_requests(folders):
    values=[read(p) for folder in folders for p in folder.glob('*.response.json')]
    return {'requests':len(values),'accounted_tokens':sum(v['accounted_tokens'] for v in values),
            'known_tokens':sum((v.get('usage') or {}).get('total_tokens',0) for v in values),
            'unknown_usage_requests':sum(v.get('usage') is None for v in values)}


def ledger():
    """Valid method calls, including retained earlier runs; not total charged calls."""
    return sum_requests([p for p in ROOT.glob('rep_*') if p.is_dir()])


def new_request_ledger():
    amendment=read(AMENDMENT)
    return sum_requests([ROOT/f'rep_{rep:02d}_{method}' for rep in amendment['rerun_paired_groups'] for method in ['craft','gandalf']])


def billing_totals():
    a=read(AMENDMENT);new=new_request_ledger()
    return {k:a['all_prior_V1_and_V2_cost'][k]+new[k] for k in new}


def prepare():
    _base_verify()
    assert not ROOT.exists() and not AMENDMENT.exists()
    assert read(OLD_ROOT/'performance_completed.json')['method_runs']==20
    selection=read(OLD_ROOT/'budget_censoring.json')
    affected=selection['affected_paired_groups'];retained=[rep for rep in range(1,11) if rep not in affected]
    assert affected==[8,9,10] and retained==list(range(1,8))
    # Selection reads resource terminal flags only; numerical outcomes do not choose runs.
    for rep in retained:
        for method in ['craft','gandalf']:
            source=OLD_ROOT/f'rep_{rep:02d}_{method}'
            done=read(source/'completed.json')
            assert all(read(source/name)['final'].get('terminal_failure')!='campaign_request_or_token_budget' for name in done['terminal_files'])
    previous=read(BASE/'results/fixed_formal_20261106/disposition.json')['ledger_including_pending_interruption']
    old_v2=sum_requests([p for p in OLD_ROOT.glob('rep_*') if p.is_dir()])
    censored=sum_requests([OLD_ROOT/f'rep_{rep:02d}_{method}' for rep in affected for method in ['craft','gandalf']])
    prior={k:previous[k]+old_v2[k] for k in previous}
    amendment={'id':'M5_V2_accounting_guard_amendment_20261107','base_protocol_sha256':sha(CONFIG),
      'reason':'An agent-defined conservative billing guard censored groups 8-10. Change guard only; obtain equal per-case repair opportunity, no outcome selection.',
      'old_combined_token_cap':2000000,'new_combined_token_cap':3000000,'combined_request_cap':1350,
      'source_model_oracle_and_per_case_limits_unchanged':True,'per_case_requests':3,
      'retained_paired_groups':retained,'rerun_paired_groups':affected,
      'selection_rule':'repeat both methods of every paired group with any campaign_request_or_token_budget final; retain ALL other complete groups, including lower numerical scores',
      'V1_cost':previous,'old_V2_all_cost':old_v2,'old_V2_budget_censored_group_cost':censored,
      'all_prior_V1_and_V2_cost':prior,'remaining_new_request_cap':1350-prior['requests'],
      'remaining_new_accounted_token_cap':3000000-prior['accounted_tokens'],
      'copied_runs_not_charged_twice':True,'old_data_preserved':str(OLD_ROOT.relative_to(BASE)),
      'wrapper_sha256':sha(Path(__file__)),'base_locked_auxiliary_sha256':read(CONFIG)['auxiliary_sha256']}
    ROOT.mkdir(parents=True)
    origins=[]
    for rep in retained:
        for method in ['craft','gandalf']:
            source=(OLD_ROOT/f'rep_{rep:02d}_{method}').resolve();dest=(ROOT/source.name).resolve()
            assert source.is_relative_to(BASE) and dest.is_relative_to(ROOT)
            expected={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}
            shutil.copytree(source,dest)
            assert all(sha(dest/name)==value for name,value in expected.items())
            origin={'rep':rep,'method':method,'source':str(source.relative_to(BASE)),'file_sha256':expected,
                    'original_process_timing_retained_no_splicing':True,'budget_uncensored':True}
            write(dest/'origin.json',origin);origins.append({'rep':rep,'method':method,'source':origin['source'],'origin_sha256':sha(dest/'origin.json')})
    write(AMENDMENT,amendment)
    write(PREP/'accounting_amendment_lock.json',{'amendment_sha256':sha(AMENDMENT),'wrapper_sha256':sha(Path(__file__))})
    write(ROOT/'retained_origins.json',{'origins':origins,'all_uncensored_groups_retained':True,'no_numerical_score_selection':True})
    print({'retained_groups':retained,'repeat_full_pairs':affected,'prior_cost':prior,'new_available_tokens':amendment['remaining_new_accounted_token_cap']},flush=True)


def verify_config():
    cfg=copy.deepcopy(_base_verify());a=read(AMENDMENT);lock=read(PREP/'accounting_amendment_lock.json')
    assert sha(AMENDMENT)==lock['amendment_sha256'] and sha(Path(__file__))==lock['wrapper_sha256']
    assert sha(CONFIG)==a['base_protocol_sha256']
    cfg['accounting_amendment']=a
    cfg['limits']['campaign_requests']=a['combined_request_cap']
    cfg['limits']['campaign_accounted_tokens']=a['new_combined_token_cap']
    cfg['combined_V1_V2_accounted_token_cap']=a['new_combined_token_cap']
    cfg['combined_V1_V2_request_cap']=a['combined_request_cap']
    return cfg


def scheduler_config():
    cfg=verify_config();a=cfg['accounting_amendment']
    cfg['limits']['campaign_requests']=a['remaining_new_request_cap']
    cfg['limits']['campaign_accounted_tokens']=a['remaining_new_accounted_token_cap']
    cfg['billing_ledger_scope']='new groups 8-10 requests only; earlier charges subtracted up front, copied 1-7 not charged twice'
    return cfg


def performance():
    verify_config();engine.ROOT=ROOT;engine.verify_config=scheduler_config;engine.ledger=new_request_ledger
    engine.run()
    result=read(ROOT/'performance_completed.json')
    result.update(valid_method_ledger=ledger(),new_only_billing_ledger=new_request_ledger(),total_billing_ledger=billing_totals(),
                  accounting_amendment_sha256=sha(AMENDMENT),all_original_uncensored_pairs_retained=True)
    write(ROOT/'performance_completed.json',result)


def coverage():
    verify_config();engine.ROOT=ROOT;engine.verify_config=verify_config
    engine.replay()


def status():
    a=read(AMENDMENT);runs=[]
    for folder in sorted(ROOT.glob('rep_*')):
        if not folder.is_dir():continue
        row={'run':folder.name,'tasks':len(list(folder.glob('*.terminal.json'))),'done':(folder/'completed.json').exists()}
        if row['done']:
            terms=[read(folder/file) for file in read(folder/'completed.json')['terminal_files']]
            row.update(execution=sum(t['final']['pair_exec'] for t in terms),numerical=sum(t['final']['reference_match'] for t in terms))
        runs.append(row)
    print({'completed_runs':sum(r['done'] for r in runs),'terminal_rows':sum(r['tasks'] for r in runs),
           'valid_method_ledger':ledger(),'total_billing':billing_totals(),'runs':runs},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',required=True,choices=['prepare','performance','coverage','status'])
    {'prepare':prepare,'performance':performance,'coverage':coverage,'status':status}[parser.parse_args().phase]()


if __name__=='__main__':main()
