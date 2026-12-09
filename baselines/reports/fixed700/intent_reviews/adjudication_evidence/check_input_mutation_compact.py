"""Compact read-only input state probe for explicitly selected large frozen cases."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import torch

parser=argparse.ArgumentParser();parser.add_argument('case_ids',nargs='+');args=parser.parse_args()
root=Path(__file__).resolve().parents[5]
for cid in args.case_ids:
 fixture=root/'baselines/runs/fixed700-20261203/dllens/fixtures'/cid
 meta=json.loads((fixture/'frozen_case.json').read_text());torch.manual_seed(meta['seed'])
 source=runpy.run_path(str(fixture/'source.py'));inputs=source['load_inputs'](fixture/'inputs.npz')
 old={k:v.clone() for k,v in inputs.items()};result=source['call'](inputs)
 r={'case_id':cid,'source_api':meta['source_api'],'seed':meta['seed'],'invocation':meta['call_kwargs'],
    'returned_shape':list(result.shape),'returned_dtype':str(result.dtype),'fixture_files_modified':False,
    'inputs':{k:{'shape':list(v.shape),'dtype':str(v.dtype),'values_changed':not torch.equal(old[k],v),
                 'result_is_input':result is v,'before_sample':old[k].flatten()[:16].tolist(),
                 'after_sample':v.flatten()[:16].tolist(),
                 'before_sha256':hashlib.sha256(old[k].numpy().tobytes()).hexdigest(),
                 'after_sha256':hashlib.sha256(v.numpy().tobytes()).hexdigest()} for k,v in inputs.items()}}
 p=Path(__file__).with_name('input_mutation_compact_'+cid+'.json')
 if p.exists():raise ValueError('Preserve prior probe')
 p.write_text(json.dumps(r,indent=2)+'\n')
 print(cid,{k:(v['values_changed'],v['result_is_input']) for k,v in r['inputs'].items()})
