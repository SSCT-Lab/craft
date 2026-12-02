"""Freeze version-specific Python coverage files and verify oracle/source-lock invariants."""
from __future__ import annotations
import sys
import numpy as np
import torch
import tensorflow as tf
import keras
from pathlib import Path
from fixed_common import BASE, EXPERIMENT, SUITE, read, write, sha, compare_arrays, verify_sources
from fixed_craft import comparator, bind_case, SourceContractError


def main():
    target=BASE/'configs/fixed_coverage_scope.json'
    if target.exists(): raise SystemExit('Scope is already frozen')
    roots={'tensorflow':Path(tf.__file__).parent,'keras':Path(keras.__file__).parent,'pytorch':Path(torch.__file__).parent}
    relative={
      'tensorflow':['python/ops/'+n+'.py' for n in ['math_ops','gen_math_ops','array_ops','gen_array_ops','nn_ops','nn_impl','gen_nn_ops']],
      'keras':['src/layers/activations/'+n+'.py' for n in ['elu','leaky_relu','relu','softmax','activation']] +
              ['src/layers/pooling/'+n+'.py' for n in ['average_pooling2d','average_pooling3d','max_pooling2d','max_pooling3d','base_pooling']] +
              ['src/ops/numpy.py','src/backend/tensorflow/nn.py','src/backend/tensorflow/numpy.py','src/layers/reshaping/reshape.py','src/layers/layer.py'],
      'pytorch':['nn/functional.py','_tensor.py','functional.py','nn/modules/activation.py','nn/modules/pooling.py','nn/modules/module.py']}
    groups={g:[{'path':str(roots[g]/p),'sha256':sha(roots[g]/p)} for p in names] for g,names in relative.items()}
    sys.path.insert(0,str(EXPERIMENT/'.deps'))
    import coverage
    cov=coverage.Coverage(data_file=None,branch=True,config_file=False)
    # Empty analysis data otherwise reports has_arcs=False and a zero branch denominator.
    cov.get_data().add_arcs({rows[0]['path']: [] for rows in groups.values()})
    for rows in groups.values():
        for row in rows:
            analysis=cov._analyze(row['path'])
            row['executable_lines']=len(analysis.statements)
            row['branch_exits']=sum(total for total,taken in analysis.branch_stats().values())
    write(target,{'kind':'fixed_python_scope_not_native_kernel_coverage','groups':groups,
                  'library_versions':{'tensorflow':tf.__version__,'keras':keras.__version__,'torch':torch.__version__},
                  'coverage_version':coverage.__version__,'selection_uses_method_outcomes':False})
    checks={}
    a=np.array([1.,2.],dtype='float32')
    checks['identical']=compare_arrays(a,a)['match']
    checks['shape_mismatch_retained']=not compare_arrays(a,a.reshape(1,2))['match']
    checks['dtype_mismatch_retained']=not compare_arrays(a,a.astype('float64'))['match']
    checks['value_mismatch_retained']=not compare_arrays(a,a+1)['match']
    checks['integer_exact']=not compare_arrays(np.array([1],dtype='int64'),np.array([2],dtype='int64'))['match']
    checks['structure_mismatch_retained']=not compare_arrays(a,{'tuple':[]})['match']
    task=read(SUITE/'manifest.json')['tasks'][0]
    with np.load(SUITE/task['arrays_file']) as frozen: array=frozen['input']
    obj=comparator(); case={'api':task['tensorflow_api'],**task['source_inputs']}
    bound=bind_case(case,task,array,'tf')
    checks['frozen_bytes_reused']=np.array_equal(bound[task['input_key']],array)
    changed={**case,'axis':77}
    try: bind_case(changed,task,array,'tf'); checks['source_mutation_rejected']=False
    except SourceContractError: checks['source_mutation_rejected']=True
    checks['all_gandalf_hashes_match']=verify_sources()['all_hashes_match']
    write(BASE/'results/fixed_suite_preparation_20261106/measurement_acceptance.json',
          {'checks':checks,'passed':all(checks.values()),'scope_file_sha256':sha(target),
           'note':'No target operator executions or LLM calls in this acceptance phase'})
    if not all(checks.values()): raise RuntimeError(checks)
    print({'checks_passed':len(checks),'coverage_files':sum(map(len,groups.values()))},flush=True)


if __name__=='__main__':main()
