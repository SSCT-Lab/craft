"""Additional measurement checks; never changes a frozen cohort or a method outcome."""
from __future__ import annotations
import copy
import sys
import numpy as np
from fixed_common import BASE, EXPERIMENT, SUITE, read, write, sha, compare_arrays
from fixed_craft import bind_case, SourceContractError


def main():
    scope=read(BASE/'configs/fixed_coverage_scope.json')
    sys.path.insert(0,str(EXPERIMENT/'.deps')); import coverage
    cov=coverage.Coverage(data_file=None,branch=True,config_file=False)
    cov.get_data().add_arcs({rows[0]['path']:[] for rows in scope['groups'].values()})
    groups={}
    for group,rows in scope['groups'].items():
        values=[]
        for row in rows:
            assert sha(row['path'])==row['sha256']
            analysis=cov._analyze(row['path'])
            values.append({'path':row['path'],'sha256':row['sha256'],'executable_lines':len(analysis.statements),
                           'branch_exits':sum(n for n,k in analysis.branch_stats().values())})
        groups[group]=values
    checks={}
    task={'tensorflow_api':'tf.nn.softmax','pytorch_api':'torch.nn.functional.softmax','input_key':'x',
          'source_inputs':{'x':{'shape':[2,3],'dtype':'float32'},'axis':1},'abstract_op':'Softmax','group':'activation'}
    original={'api':task['pytorch_api'],**task['source_inputs']}; array=np.arange(6,dtype='float32').reshape(2,3)
    proposals={'changed_shape':{**original,'x':{'shape':[3,2],'dtype':'float32'}},
               'changed_dtype':{**original,'x':{'shape':[2,3],'dtype':'float64'}},
               'changed_axis':{**original,'axis':0},'omitted_axis':{k:v for k,v in original.items() if k!='axis'},
               'inplace':{**original,'inplace':True},'changed_api':{**original,'api':'torch.sum'}}
    for name,proposal in proposals.items():
        try: bind_case(proposal,task,array,'pt'); checks[name+'_rejected']=False
        except SourceContractError: checks[name+'_rejected']=True
    valid={**original,'axis':-1}; checks['equivalent_axis_allowed']=np.array_equal(bind_case(valid,task,array,'pt')['x'],array)
    checks['nan_location']=not compare_arrays(np.array([np.nan,1],dtype='float32'),np.array([1,np.nan],dtype='float32'))['match']
    checks['inf_sign']=not compare_arrays(np.array([np.inf],dtype='float32'),np.array([-np.inf],dtype='float32'))['match']
    checks['integer_dtype']=not compare_arrays(np.array([1],dtype='int64'),np.array([1],dtype='int32'))['match']
    report={'checks':checks,'passed':all(checks.values()),'scope_sha256':sha(BASE/'configs/fixed_coverage_scope.json'),
            'scope_files_changed':False,'correct_static_denominators':groups,
            'correction':'Original frozen scope had branch_exits=0 from empty non-arc CoverageData. This supplemental static branch denominator uses the same 28 source paths/hashes; no method outcome or cohort changed.'}
    write(BASE/'results/fixed_suite_preparation_20261106/measurement_verification.json',report)
    assert report['passed'],checks
    print({'checks_passed':len(checks),'groups':{g:{'lines':sum(r['executable_lines'] for r in rows),'branch_exits':sum(r['branch_exits'] for r in rows)} for g,rows in groups.items()}})


if __name__=='__main__':main()
