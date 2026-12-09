"""Observe input mutation/aliasing for explicitly named frozen source cases only."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import runpy
import numpy as np
import torch

parser=argparse.ArgumentParser();parser.add_argument('case_ids',nargs='+');args=parser.parse_args()
root=Path(__file__).resolve().parents[5]
for case_id in args.case_ids:
 fixture=root/'baselines/runs/fixed700-20261203/dllens/fixtures'/case_id
 files=[p for p in fixture.iterdir() if p.is_file()]
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 metadata=json.loads((fixture/'frozen_case.json').read_text());seed=metadata['seed']
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 functions=runpy.run_path(str(fixture/'source.py'));inputs=functions['load_inputs'](fixture/'inputs.npz')
 before={k:v.clone() for k,v in inputs.items()}
 result=functions['call'](inputs)
 record={'case_id':case_id,'seed':seed,'source_api':metadata['source_api'],
         'invocation':metadata['call_kwargs'],
         'inputs':{k:{'shape':list(v.shape),'dtype':str(v.dtype),'before_values':before[k].tolist(),
                      'after_values':v.tolist(),'values_changed':not torch.equal(before[k],v),
                      'result_is_input':result is v} for k,v in inputs.items()},
         'returned_shape':list(result.shape),'returned_dtype':str(result.dtype),
         'fixture_files_modified':False,'fixture_sha256':hashes}
 assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 output=Path(__file__).with_name('input_mutation_'+case_id+'.json')
 if output.exists():raise ValueError('Preserve the existing probe')
 output.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
 print(case_id,{k:(v['values_changed'],v['result_is_input']) for k,v in record['inputs'].items()})
