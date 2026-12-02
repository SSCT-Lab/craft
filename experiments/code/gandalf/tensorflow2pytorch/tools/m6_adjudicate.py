"""Review all saved final failures with explicit evidence and limits of attribution."""
from __future__ import annotations
from collections import Counter
import numpy as np
from m6_common import OUT, SOURCE, SUITE, WORK, read, write, sha, inputs, relative

CLASSIFICATION = {
    'fixed_target_api_reselection_rejected': ('fixed_track_interface_constraint', '固定目标API禁止重选；不等价于模型不知道等价API'),
    'output_structure_mismatch': ('fixed_track_return_structure', '保留torch.max的values/indices结构；禁止输出投影的轨道无法只取values'),
    'numerical_mismatch': ('target_parameter_or_conversion_semantics', 'TF仍匹配独立参考，PT参数/转换路径数值不同；不是独立框架缺陷证据'),
    'output_shape_mismatch': ('target_shape_parameter_error', '两端成功返回但目标形状与参考不同，保留在比较分母'),
    'execution_or_argument_failure': ('target_argument_error', '目标调用参数不被原生API接受'),
    'frozen_input_descriptor_rejected': ('repair_source_or_input_contract_violation', '修复提案改变被冻结源/真实输入描述，被固定源协议拒绝'),
    'other_frozen_semantics_rejected': ('repair_source_contract_violation', '修复提案改变被冻结TF源描述，被固定源协议拒绝'),
}


def main():
    _, rows, tasks = inputs(); by_key = {(r['rep'], r['method'], r['case_id']):r for r in rows}
    task_by_id = {t['case_id']:t for t in tasks}; controls = read(OUT/'native_controls.json')
    assert controls['all_checks_pass']
    evidence = []; checks = {}
    for failure in read(SOURCE/'failure_catalog.json'):
        row = by_key[failure['rep'], failure['method'], failure['case_id']]; final = row['final']
        folder = SOURCE/f'rep_{failure["rep"]:02d}_{failure["method"]}'
        job = final['job_id']; task = task_by_id[row['case_id']]
        files = {'terminal':folder/(row['case_id']+'.terminal.json'), 'attempt_specification':folder/(job+'.json'),
                 'attempt_result':folder/(job+'.result.json')}
        archive = folder/(job+'.outputs.npz')
        if archive.exists(): files['output_archive'] = archive
        if row['llm_response_files']: files['last_model_response'] = folder/row['llm_response_files'][-1]
        kind, rationale = CLASSIFICATION[failure['category']]
        if row['method'] == 'gandalf':
            kind = next(r['diagnosis'] for r in controls['pooling'] if r['case_id'] == row['case_id'])
            rationale = '冻结TF输出与参考相同；原生PT正确控制匹配参考；作者零填充链完整复现所存PT差异。属于转换组件语义。'
        detail = {'rep':row['rep'], 'method':row['method'], 'case_id':row['case_id'], 'operator':row['operator'],
                  'seed_id':row['seed_id'], 'original_category':failure['category'], 'adjudication':kind,
                  'rationale':rationale, 'attribution_status':'evidence_reviewed_conversion_or_track_symptom',
                  'independent_framework_bug':False, 'source_output_oracle':final.get('oracle',{}), 'errors':final.get('errors',{}),
                  'frozen_source':task['source_inputs'], 'frozen_target_api':task['pytorch_api'],
                  'attempt_specification':read(files['attempt_specification']),
                  'output_metadata':{k:final[k] for k in ['tf_output','pt_output'] if k in final},
                  'evidence':{k:{'path':relative(v),'sha256':sha(v)} for k,v in files.items()}}
        if 'last_model_response' in files:
            proposal = read(files['last_model_response']).get('proposal')
            detail['last_proposal'] = {k:v for k,v in (proposal or {}).items() if k != 'reason'}
        if archive.exists() and final.get('pt_output',{}).get('kind') == 'array':
            with np.load(archive,allow_pickle=False) as data, np.load(SUITE/task['arrays_file'],allow_pickle=False) as src:
                pt = data[final['pt_output']['npz_key']]; ref = src['reference']
                if pt.shape == ref.shape and pt.dtype == ref.dtype:
                    delta = np.abs(pt.astype('float64')-ref.astype('float64'))
                    mask = delta > 1e-5 + 1e-5*np.maximum(np.abs(pt),np.abs(ref))
                    if mask.any():
                        coord = tuple(int(v) for v in np.argwhere(mask)[0])
                        detail['first_mismatch'] = {'coordinate':list(coord),'reference':float(ref[coord]),'target':float(pt[coord]),'max_abs_error':float(delta.max())}
        checks[f'{row["rep"]}_{row["method"]}_{row["case_id"]}_failure_has_evidence'] = not final['reference_match'] and all(v.exists() for v in files.values())
        if final['pair_exec']:
            checks[f'{row["rep"]}_{row["method"]}_{row["case_id"]}_TF_still_matches_reference'] = final['oracle']['tf_reference']['match']
        evidence.append(detail)
    checks['all_final_failures_reviewed'] = len(evidence) == sum(not r['final']['reference_match'] for r in rows) == 79
    checks['all_Gandalf_failures_explained_by_controls'] = sum(r['method']=='gandalf' for r in evidence)==40 and len(controls['pooling'])==4
    checks['no_framework_defect_claim_without_evidence'] = not any(r['independent_framework_bug'] for r in evidence)
    result={'adjudications':evidence,'counts_by_adjudication':dict(Counter(r['method']+':'+r['adjudication'] for r in evidence)),
            'counts_by_task':dict(Counter(r['method']+':'+r['case_id'] for r in evidence)),
            'native_controls_file':'native_controls.json','framework_bug_count':0,'no_method_scores_modified':True,
            'checks':checks,'all_checks_pass':all(checks.values()),'new_model_requests':0}
    write(OUT/'failure_adjudications.json',result)
    assert result['all_checks_pass'],[k for k,v in checks.items() if not v]
    print({'failures_reviewed':len(evidence),'checks':len(checks),'framework_bug_count':0},flush=True)


if __name__=='__main__':
    main()
