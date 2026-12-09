"""Verify the already-recorded PT-to-TF layout recovery, without assigning P."""
import json
from pathlib import Path

import numpy as np

from experiments.code.shared.checkpoints import atomic_json, digest, load
from .output_policy_review import DIRECTORY, ROOT


def verify():
    entries = [e for e in load(DIRECTORY / 'manifest.json')['cases']
               if e['cohort'] == 'fixed700' and e['method'] == 'gandalf']
    rows = []
    for entry in entries:
        material = Path(entry['material_path'])
        if digest(material) != entry['material_sha256']:
            raise ValueError('Changed material')
        folder = Path(entry['audit']['target_code_path']).parent
        binding = load(folder / 'binding.json')
        order = binding['torch_to_tensorflow_permutation']
        arrays = {}
        for name in ['target_outputs', 'source_layout_outputs', 'reference_outputs']:
            with np.load(folder / (name + '.npz'), allow_pickle=False) as archive:
                if archive.files != ['output_0']:
                    raise ValueError('Unexpected output structure')
                arrays[name] = archive['output_0']
        raw, canonical, source = (arrays[name] for name in ['target_outputs', 'source_layout_outputs', 'reference_outputs'])
        inverse = np.argsort(order)
        if raw.dtype != canonical.dtype or not np.array_equal(raw.transpose(inverse), canonical, equal_nan=True):
            raise ValueError('Saved source-layout output is not the actual inverse permutation')
        if source.shape != canonical.shape or source.dtype != canonical.dtype:
            raise ValueError('Recorded source-layout output has different shape or dtype')
        diagnostic = load(folder / 'numeric_diagnostic.json')
        agrees = bool(np.allclose(source, canonical, atol=1e-5, rtol=1e-5, equal_nan=True))
        if not agrees or diagnostic['agrees'] != agrees:
            raise ValueError('Saved diagnostic or canonical values differ')
        attempts = sorted(p.name for p in folder.parent.glob('attempt_[0-9][0-9][0-9][0-9]'))
        if attempts != ['attempt_0001']:
            raise ValueError('Expected one original native execution')
        rows.append({'case_id': entry['case_id'], 'review_id': entry['review_id'], 'source_api': entry['source_api'],
                     'raw_shape': list(raw.shape), 'source_layout_shape': list(canonical.shape),
                     'dtype': str(canonical.dtype), 'inverse_axes': inverse.tolist(),
                     'inverse_exact': True, 'source_numeric_diagnostic': agrees, 'P_assigned': False,
                     'retry_count': 0, 'new_execution_or_generation': False,
                     'evidence_sha256': {str(folder / name): digest(folder / name) for name in
                                        ['binding.json','execution.json','target_outputs.npz',
                                         'source_layout_outputs.npz','reference_outputs.npz','numeric_diagnostic.json']}})
    result = {'cases': rows, 'checked': len(rows), 'all_checks_passed': True,
              'numeric_agreement_is_P': False, 'LLM_generation_requests': 0, 'target_reexecuted': False}
    atomic_json(DIRECTORY / 'pt2tf_output_verification.json', result)
    return {'checked': len(rows), 'all_checks_passed': True}


if __name__ == '__main__':
    print(json.dumps(verify()))
