"""M1: select by static expressibility and TF reference only, before any target execution."""
from __future__ import annotations
import inspect
import time
import sys
import numpy as np
import torch
import tensorflow as tf
from fixed_common import BASE, SNAP, SUITE, read, write, sha, digest, verify_sources, array_record
from fixed_contracts import contract
from fixed_craft import comparator


def main():
    if SUITE.exists(): raise SystemExit('Frozen suite already exists; do not overwrite')
    start = time.perf_counter(); provenance = verify_sources(); obj = comparator()
    aliases = read(BASE/'configs/fixed_suite_operator_candidates.json')['operators']
    by_api = {a:r for r in aliases for a in r['tensorflow_apis']}
    seeds = [s for s in read(SNAP/'candidate_manifest.json')['seeds'] if s['tensorflow_api'] in by_api]
    qualified=[]; excluded=[]; docs={}
    for index, seed in enumerate(sorted(seeds,key=lambda s:s['seed_id'])):
        row, reason = contract(seed, by_api[seed['tensorflow_api']])
        if reason:
            excluded.append({'seed_id':seed['seed_id'],'reason':reason,'stage':'static_contract'})
            continue
        np.random.seed(61000+index)
        array = obj.generate_numpy_data(row['source_inputs'][row['input_key']])
        tf_case = {'api':seed['tensorflow_api'], **row['source_inputs']}
        concrete = dict(tf_case); concrete[row['input_key']] = array
        try:
            function = obj.get_operator_function(seed['tensorflow_api'],'tf')
            args, kwargs = obj.prepare_arguments(concrete,'tf')
            reference = np.asarray(function(*args,**kwargs).numpy())
            if not np.all(np.isfinite(reference)): raise ValueError('nonfinite reference in finite first wave')
        except Exception as e:
            excluded.append({'seed_id':seed['seed_id'],'reason':type(e).__name__+': '+str(e),'stage':'independent_tf_qualification'})
            continue
        case_id = 'task_%03d' % (len(qualified)+1)
        path = SUITE/'arrays'/(case_id+'.npz'); path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path, input=array, reference=reference)
        qualified.append({**row,'case_id':case_id,'seed_id':seed['seed_id'], 'case_index':seed['case_index'],
                          'tensorflow_api':seed['tensorflow_api'],'pytorch_api':seed['pytorch_api'],
                          'generation_seed':61000+index, 'arrays_file':path.relative_to(SUITE).as_posix(),
                          'arrays_sha256':sha(path),'input':array_record(array),'reference':array_record(reference),
                          'native_source':by_api[seed['tensorflow_api']]['abstract_op']})
        for api,framework in [(seed['tensorflow_api'],'tf'),(seed['pytorch_api'],'torch')]:
            if api not in docs:
                # Read installed official docstrings only. Target function is not called during selection.
                docs[api] = (inspect.getdoc(obj.get_operator_function(api,framework)) or '')[:14000]
    ordered = sorted(qualified,key=lambda r:(r['case_index'],r['abstract_op'],r['seed_id']))
    pilot = [r['case_id'] for r in ordered[:24]]
    write(SUITE/'api_docs.json',docs)
    manifest = {'kind':'fixed_source_component_suite','selection_uses_pytorch_outcomes':False,
                'source_candidates':len(seeds),'qualified_count':len(qualified),'excluded_count':len(excluded),
                'qualified_operators':sorted({r['abstract_op'] for r in qualified}),
                'pilot_selection_rule':'case_index then abstract_op then seed_id, first min(24,N); frozen before target execution',
                'pilot_case_ids':pilot,'tasks':qualified,'exclusions':excluded,
                'runtime':{'python':sys.version,'numpy':np.__version__,'tensorflow':tf.__version__,'torch':torch.__version__},
                'provenance':provenance,'craft_helper_extraction':obj.extraction_provenance,
                'shared_qualification_wall_seconds':time.perf_counter()-start,
                'fixed_source_craft_scope':'original helpers and prompt; repair-only, stop on strict independent-reference success; no source mutation',
                'gandalf_scope':'native interpreter calls and returned operators; no graph generator, DQN, environment, reward or MR implementation'}
    write(SUITE/'manifest.json',manifest)
    files={p.relative_to(SUITE).as_posix():sha(p) for p in SUITE.rglob('*') if p.is_file()}
    write(SUITE/'lock.json',{'files':files,'manifest_sha256':sha(SUITE/'manifest.json'),'tasks_hash':digest(qualified)})
    print(json_summary(manifest),flush=True)


def json_summary(m):
    import json
    return json.dumps({k:v for k,v in m.items() if k in ['source_candidates','qualified_count','excluded_count','qualified_operators','pilot_case_ids','shared_qualification_wall_seconds']},ensure_ascii=False)


if __name__ == '__main__': main()
