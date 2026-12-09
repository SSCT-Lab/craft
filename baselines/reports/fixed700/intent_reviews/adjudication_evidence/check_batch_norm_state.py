"""Observe frozen training BN state, independently of target numerical agreement."""
import hashlib
import json
from pathlib import Path
import runpy
import torch

root=Path(__file__).resolve().parents[5]
records=[]
for cid in ['pttf-71c3626020bf62cc','pttf-cc2dbf78557a4609','pttf-5ef01a47c91bc42c']:
 fixture=root/'baselines/runs/fixed700-20261203/dllens/fixtures'/cid
 source=runpy.run_path(str(fixture/'source.py'));inputs=source['load_inputs'](fixture/'inputs.npz')
 old_mean=inputs['v2'].clone();old_var=inputs['v3'].clone();x=inputs['v1']
 output=source['call'](inputs)
 records.append({'case_id':cid,'input_shape':list(x.shape),'input_dtype':str(x.dtype),
  'returned_shape':list(output.shape),'returned_dtype':str(output.dtype),
  'running_mean_changed':not torch.equal(old_mean,inputs['v2']),
  'running_var_changed':not torch.equal(old_var,inputs['v3']),
  'mean_matches_point9_old_point1_batch':bool(torch.allclose(inputs['v2'],.9*old_mean+.1*x.mean(0),atol=1e-6,rtol=1e-6)),
  'variance_matches_unbiased_update':bool(torch.allclose(inputs['v3'],.9*old_var+.1*x.var(0,unbiased=True),atol=1e-6,rtol=1e-6)),
  'mean_before_sha256':hashlib.sha256(old_mean.numpy().tobytes()).hexdigest(),
  'mean_after_sha256':hashlib.sha256(inputs['v2'].numpy().tobytes()).hexdigest(),
  'variance_before_sha256':hashlib.sha256(old_var.numpy().tobytes()).hexdigest(),
  'variance_after_sha256':hashlib.sha256(inputs['v3'].numpy().tobytes()).hexdigest(),
  'fixture_files_modified':False})
Path(__file__).with_suffix('.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(records,indent=2))
