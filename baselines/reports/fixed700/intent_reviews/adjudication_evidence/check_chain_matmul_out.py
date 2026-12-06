"""Read-only fixture probe: record returned value versus explicit out state."""
import hashlib
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[5]
records = []
for case_id in ['pttf-6c60482d18546c9a', 'pttf-62229cc9fc8a33a6']:
    fixture = ROOT / 'baselines/runs/fixed700-20261203/dllens/fixtures' / case_id
    functions = runpy.run_path(str(fixture / 'source.py'))
    inputs = functions['load_inputs'](fixture / 'inputs.npz')
    before_shape = list(inputs['v1'].shape)
    # numpy() shares storage and can make a tensor non-resizable. Inspect a
    # clone so that the observation does not change the source call semantics.
    before = hashlib.sha256(inputs['v1'].clone().numpy().tobytes()).hexdigest()
    result = functions['call'](inputs)
    after = hashlib.sha256(inputs['v1'].clone().numpy().tobytes()).hexdigest()
    records.append({'case_id': case_id, 'out_before_shape': before_shape,
                    'out_after_shape': list(inputs['v1'].shape),
                    'returned_shape': list(result.shape), 'returned_dtype': str(result.dtype),
                    'result_is_out': result is inputs['v1'], 'out_storage_changed': before != after,
                    'result_equals_single_operand': bool(result.equal(inputs['v0'])),
                    'fixture_files_modified': False})
Path(__file__).with_suffix('.json').write_text(json.dumps(records, indent=2) + '\n')
