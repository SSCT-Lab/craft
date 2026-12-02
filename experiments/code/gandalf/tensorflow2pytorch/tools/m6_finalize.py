"""Verify M6 outputs and immutable M5 inputs before marking the milestone complete."""
from __future__ import annotations
import ast
from datetime import datetime, timezone, timedelta
import re
import xml.etree.ElementTree as ET
import numpy as np
import scipy
from scipy.stats import bootstrap
from PIL import Image
from m6_common import BASE, EXPERIMENT, REPO, SUITE, WORK, CONFIG, CFG, OUT, SOURCE, LABELS, read, write, sha, inputs, relative
from formal_campaign_v2_full import verify_config, ledger, billing_totals
from verify_upstream import audit

SCRIPTS=['m6_common.py','m6_statistics.py','m6_coverage.py','m6_native_controls.py','m6_adjudicate.py','m6_report.py','m6_finalize.py']


def main():
    source, rows, tasks=inputs();verify_config()
    s=read(OUT/'statistics.json');cov=read(OUT/'coverage_curves.json');native=read(OUT/'native_controls.json');failure=read(OUT/'failure_adjudications.json')
    lock=read(OUT/'input_lock.json');checks={}
    checks['M5_all_input_bytes_unchanged']=all(sha(SOURCE/name)==expected for name,expected in lock['files'].items())
    checks['M5_no_added_or_missing_files']=set(lock['files'])=={p.relative_to(SOURCE).as_posix() for p in SOURCE.rglob('*') if p.is_file()}
    checks['analysis_protocol_unchanged']=sha(CONFIG)==lock['protocol_sha256']
    checks['model_request_ledger_unchanged']=ledger()==CFG['baseline_valid_ledger'] and billing_totals()==CFG['baseline_total_billing']
    checks['all_statistics_checks_pass']=s['all_checks_pass'] and all(s['checks'].values())
    checks['all_coverage_checks_pass']=cov['all_checks_pass'] and all(cov['checks'].values())
    checks['all_native_controls_pass']=native['all_checks_pass'] and len(native['checks'])==22
    checks['all_failure_reviews_pass']=failure['all_checks_pass'] and all(failure['checks'].values()) and len(failure['adjudications'])==79
    checks['all_original_GitHub_408_verified']=sum(r['downloaded_file_count'] for r in audit(False,False))==408
    checks['no_new_Gandalf_files']=set(read(BASE/'patches/manifest.json')['all_working_file_hashes'])=={p.relative_to(WORK).as_posix() for p in WORK.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    for snapshot in [EXPERIMENT/'inputs/snapshot_20261104',BASE/'inputs/snapshot_20261105']:
        manifest=read(snapshot/'manifest.json')
        checks[relative(snapshot) if snapshot.is_relative_to(BASE) else 'old_snapshot_original_CRAFT_unchanged']=all(sha(REPO/r['original'])==r['sha256'] for r in manifest['files'] if 'original' in r)
        checks[snapshot.name+'_snapshots_unchanged']=all(sha(snapshot/r['path'])==r['sha256'] for r in manifest['files'])
    checks['28_library_source_files_unchanged']=all(sha(r['path'])==r['sha256'] for group in read(BASE/'configs/fixed_coverage_scope.json')['groups'].values() for r in group)
    checks['no_root_coverage_file']=not (REPO/'.coverage').exists()
    checks['all_analysis_sources_parse']=all(ast.parse((BASE/'tools'/name).read_text('utf-8')) is not None for name in SCRIPTS)
    # Independent SciPy implementation cross-check of the paired primary interval.
    cr=np.array([r['end_to_end_numerical_rate']/45 for r in s['methods']['craft_repaired']['per_run']])
    gr=np.array([r['end_to_end_numerical_rate']/45 for r in s['methods']['gandalf_component']['per_run']])
    cross=bootstrap((cr,gr),lambda a,b,axis:np.mean(a-b,axis=axis),paired=True,vectorized=True,
                    n_resamples=CFG['bootstrap']['n_resamples'],method='percentile',
                    random_state=np.random.default_rng(CFG['bootstrap']['run_seed']))
    primary=s['comparisons']['craft_repaired_minus_gandalf_component']['end_to_end_numerical_rate']
    checks['paired_interval_matches_independent_SciPy']=bool(np.allclose([cross.confidence_interval.low,cross.confidence_interval.high],[primary['low'],primary['high']],rtol=0,atol=1e-12))
    # Exact finite bootstrap distribution of the ten observed integer run differences.
    d=np.rint((cr-gr)*45).astype(int);assert set(d)<=set([-1,0,1])
    pmf=np.array([(d==-1).mean(),(d==0).mean(),(d==1).mean()]);distribution=np.array([1.])
    for _ in range(10):distribution=np.convolve(distribution,pmf)
    quantiles=[(int(np.searchsorted(np.cumsum(distribution),q))-10)/450 for q in [.025,.975]]
    checks['primary_interval_matches_exact_bootstrap_quantiles']=bool(np.allclose(quantiles,[primary['low'],primary['high']],rtol=0,atol=1e-12))
    with np.load(OUT/'resampling_indices.npz',allow_pickle=False) as archive:
        ri=archive['run_indices'];ai=archive['api_indices']
        checks['saved_run_indices_reproducible']=np.array_equal(ri,np.random.default_rng(CFG['bootstrap']['run_seed']).integers(0,10,size=(20000,10)))
        checks['saved_API_indices_reproducible']=np.array_equal(ai,np.random.default_rng(CFG['bootstrap']['api_seed']).integers(0,23,size=(20000,23)))
    api_lookup={(r['method'],r['operator']):r for r in s['per_api']}
    differences=[api_lookup['craft_repaired',op]['end_to_end_numerical_rate']-api_lookup['gandalf_component',op]['end_to_end_numerical_rate'] for op in s['operators']]
    checks['reported_API_win_tie_counts_match']=sum(d>0 for d in differences)==3 and sum(d<0 for d in differences)==1 and sum(d==0 for d in differences)==19
    figures=read(OUT/'figure_manifest.json')['figures'];image_checks=[]
    for figure in figures:
        path=OUT/figure['file'];assert sha(path)==figure['sha256']
        if path.suffix=='.png':
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im: image_checks.append({'file':figure['file'],'width':im.width,'height':im.height,'passed':im.width>=1000 and im.height>=650})
        else:ET.parse(path)
    checks['five_PNG_five_SVG_valid']=len(figures)==10 and len(image_checks)==5 and all(r['passed'] for r in image_checks)
    checks['native_control_array_hashes']=all(sha(OUT/r['arrays_file'])==r['arrays_sha256'] for r in native['pooling'])
    checks['all_failure_evidence_hashes_match']=all(sha(BASE/e['path'])==e['sha256'] for r in failure['adjudications'] for e in r['evidence'].values())
    checks['all_five_LaTeX_tables_exist']=all((OUT/'summary_tables'/(name+'.tex')).exists() for name in ['main_outcomes','per_api','api_macro','fixed_coverage','processing_cost'])
    # This file must exist for the report's self-link; it is initially incomplete.
    write(OUT/'verification.json',{'passed':False,'status':'verifying_delivery_links'})
    docs=[EXPERIMENT/'README.md',BASE/'README.md',BASE/'docs/EXPERIMENT_PLAN.md',BASE/'docs/EXECUTION_MILESTONES.md',
          BASE/'docs/M6_ANALYSIS_PLAN_20261108.md',BASE/'docs/M6_ANALYSIS_REPORT_20261108.md',OUT/'paper/RESULTS_DRAFT_EN.md']
    missing=[]
    for path in docs:
        for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',path.read_text('utf-8')):
            if '://' in link or link.startswith('#'):continue
            if not (path.parent/link.split('#')[0]).resolve().exists():missing.append({'path':str(path),'link':link})
    checks['all_delivery_links_exist']=not missing
    checks['M5_previous_completion_summary_hash_valid']=sha(SOURCE/'summary.json')==read(SOURCE/'completed.json')['summary_sha256']
    checks['no_framework_defect_claims']=native['new_framework_bug_claims']==failure['framework_bug_count']==0
    report={'passed':bool(all(checks.values())),'checks':{k:bool(v) for k,v in checks.items()},'missing_links':missing,
            'M5_files_verified':len(lock['files']),'data_analysis_checks':len(s['checks'])+len(cov['checks'])+len(native['checks'])+len(failure['checks']),
            'bootstrap_crosscheck':{'scipy_version':scipy.__version__,'scipy_interval':[float(cross.confidence_interval.low),float(cross.confidence_interval.high)],'exact_bootstrap_quantiles':quantiles},
            'visual_QA':{'PNG_files':image_checks,'manual_visual_inspection':'All five PNGs inspected in the agent image viewer; labels and legends checked; paired-run legend moved outside data.'},
            'new_model_requests':0,'updated_at':datetime.now(timezone(timedelta(hours=8))).isoformat()}
    write(OUT/'verification.json',report)
    assert report['passed'],[k for k,v in checks.items() if not v]
    outputs=['configs/m6_analysis_protocol_20261108.json','docs/M6_ANALYSIS_PLAN_20261108.md','docs/M6_ANALYSIS_REPORT_20261108.md',
             'results/m6_analysis_20261108/statistics.json','results/m6_analysis_20261108/resampling_indices.npz',
             'results/m6_analysis_20261108/coverage_curves.json','results/m6_analysis_20261108/failure_adjudications.json',
             'results/m6_analysis_20261108/native_controls.json','results/m6_analysis_20261108/summary_tables/',
             'results/m6_analysis_20261108/figures/','results/m6_analysis_20261108/paper/RESULTS_DRAFT_EN.md','results/m6_analysis_20261108/verification.json']
    assert all((BASE/name).exists() for name in outputs)
    p=read(BASE/'configs/protocol.json');p.update(stage='M6_completed_fixed_suite',updated_at=report['updated_at'],blocking_gates=[],
        analysis_results='results/m6_analysis_20261108/statistics.json',analysis_report='docs/M6_ANALYSIS_REPORT_20261108.md',
        fixed_suite_milestones_completed=True,full_original_Gandalf_search_completed=False)
    p['execution_progress'].update(M6_new_model_requests=0,M6_native_diagnostic_pooling_reduction_calls=13,M6_final_failures_reviewed=79,M6_data_analysis_checks=report['data_analysis_checks'])
    write(BASE/'configs/protocol.json',p)
    m=read(BASE/'configs/milestones.json');m.update(current_milestone='M6',last_completed_milestone='M6',updated_at=report['updated_at'],stop_point='M0-M6 fixed-suite component comparison completed; no extension experiment started')
    for row in m['milestones']:
        if row['id']=='M6':
            row.update(status='completed',outputs=outputs,evidence=['results/m6_analysis_20261108/verification.json'],
                       actual_scale={'paired_run_blocks':10,'API_categories':23,'bootstrap_resamples':20000,'coverage_replay_runs_analyzed':20,
                                     'final_failures_reviewed':79,'native_diagnostic_pooling_reduction_calls':13,'figure_pairs_PNG_SVG':5,'LaTeX_tables':5,'new_model_requests':0})
            row.pop('completed_substeps',None)
    assert all(r['status']=='completed' for r in m['milestones'])
    write(BASE/'configs/milestones.json',m)
    # Immutable input hashes are separate from the analysis/output lock.
    products=[path for path in OUT.rglob('*') if path.is_file() and 'matplotlib_cache' not in path.parts and path.name not in ['artifact_manifest.json','completed.json']]
    artifacts={relative(path):sha(path) for path in products}
    artifacts.update({relative(BASE/'tools'/name):sha(BASE/'tools'/name) for name in SCRIPTS})
    artifacts.update({str(path.relative_to(EXPERIMENT)).replace('\\','/') if not path.is_relative_to(BASE) else relative(path):sha(path) for path in docs if path.is_relative_to(BASE)})
    artifacts[relative(CONFIG)]=sha(CONFIG)
    write(OUT/'artifact_manifest.json',{'base':'tensorflow2pytorch','files':artifacts,'new_model_requests':0})
    write(OUT/'completed.json',{'milestone':'M6','verification_sha256':sha(OUT/'verification.json'),'artifact_manifest_sha256':sha(OUT/'artifact_manifest.json'),
                              'source_summary_sha256':sha(SOURCE/'summary.json'),'new_model_requests':0,'statistics_scope':'post-outcome fixed-suite conditional intervals and API sensitivity; no confirmatory superiority claim'})
    print({'M6_completed':True,'checks':len(checks),'analysis_checks':report['data_analysis_checks'],'M5_files_unchanged':len(lock['files']),'new_model_requests':0},flush=True)


if __name__=='__main__':
    main()
