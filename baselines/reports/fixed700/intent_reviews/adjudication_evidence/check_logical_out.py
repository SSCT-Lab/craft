"""Read-only observation of explicit output buffers in reviewed logical cases."""
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[5]
CASE_IDS = [
    'pttf-d387955592a910ca', 'pttf-3502ecff2d0371f2', 'pttf-264fcb6491d0bc6f',
    'pttf-7b3eee2887fb14b1', 'pttf-472d9044affe1810', 'pttf-172378e3e65ed84e',
    'pttf-cff2a66b204cce42', 'pttf-fad6f09e58a5bb12', 'pttf-896f6493ecb41b29',
    'pttf-6dc191e393c861ed', 'pttf-cdbcc1cf9307d1a2', 'pttf-264407e11a4ee167',
]
records = []
for case_id in CASE_IDS:
    fixture = ROOT / 'baselines/runs/fixed700-20261203/dllens/fixtures' / case_id
    functions = runpy.run_path(str(fixture / 'source.py'))
    inputs = functions['load_inputs'](fixture / 'inputs.npz')
    out_key = sorted(inputs)[-1]
    before = {k: {'shape': list(v.shape), 'dtype': str(v.dtype), 'values': v.clone().tolist()}
              for k, v in inputs.items()}
    result = functions['call'](inputs)
    records.append({'case_id': case_id, 'inputs_before': before, 'out_key': out_key,
                    'out_after_shape': list(inputs[out_key].shape),
                    'out_after_values': inputs[out_key].clone().tolist(),
                    'result_is_out': result is inputs[out_key],
                    'returned_shape': list(result.shape), 'returned_dtype': str(result.dtype),
                    'returned_values': result.clone().tolist(), 'fixture_files_modified': False})
Path(__file__).with_suffix('.json').write_text(json.dumps(records, indent=2) + '\n')
