"""Post-run native diagnostic controls; never a Gandalf replacement or method score."""
from __future__ import annotations
import math
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1', TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1', OMP_NUM_THREADS='1', TF_CPP_MIN_LOG_LEVEL='2')
import numpy as np
import torch
import torch.nn.functional as F
import tensorflow as tf
from m6_common import OUT, SOURCE, SUITE, WORK, read, write, sha, inputs
from fixed_common import compare_arrays


def main():
    _, _, tasks = inputs(); results = []; checks = {}
    # Every persistent Gandalf mismatch task, plus the fixed ReduceMax interface task.
    failed = sorted({r['case_id'] for r in read(SOURCE / 'failure_catalog.json') if r['method'] == 'gandalf'})
    assert failed == ['task_027', 'task_029', 'task_036', 'task_037']
    for case_id in failed:
        task = next(t for t in tasks if t['case_id'] == case_id)
        with np.load(SUITE / task['arrays_file'], allow_pickle=False) as archive:
            x = archive['input'].copy(); reference = archive['reference'].copy()
        with np.load(SOURCE / 'rep_01_gandalf' / (case_id + '_a0.outputs.npz'), allow_pickle=False) as archive:
            saved_tf = archive['tf_output'].copy(); saved_pt = archive['pt_output'].copy()
        rank = x.ndim - 2; average = task['abstract_op'].startswith('Avg')
        kernel = list(task['gandalf_params']['pool_size']); stride = list(task['gandalf_params']['stride'])
        total = [max((math.ceil(n/s)-1)*s+k-n, 0) for n, k, s in zip(x.shape[1:-1], kernel, stride)]
        tensor = torch.from_numpy(np.transpose(x, [0, x.ndim-1] + list(range(1, x.ndim-1))).copy())
        pool = getattr(F, ('avg' if average else 'max') + f'_pool{rank}d')
        # These exact four shapes were already covered by the earlier measurement audit.
        # This direct control does not generate proposals or replace any saved outputs.
        kwargs = dict(kernel_size=kernel, stride=stride, padding=0, ceil_mode=True)
        if average: kwargs['count_include_pad'] = False
        native = pool(tensor, **kwargs)
        canonical = native.permute(0, *range(2, x.ndim), 1).numpy().copy()
        odd_padding = [v for p in reversed(total) for v in (0, p % 2)]
        author_input = F.pad(tensor, odd_padding)  # explicitly reproduce documented zero fill
        author_target = pool(author_input, kernel_size=kernel, stride=stride, padding=[p//2 for p in total])
        author_canonical = author_target.permute(0, *range(2, x.ndim), 1).numpy().copy()
        tf_pool = getattr(tf.nn, ('avg' if average else 'max') + f'_pool{rank}d')
        tf_native = tf_pool(tf.convert_to_tensor(x), ksize=kernel, strides=stride, padding='SAME').numpy()
        different = ~np.isclose(saved_tf, saved_pt, atol=1e-5, rtol=1e-5)
        coordinate = tuple(int(v) for v in np.argwhere(different)[0])
        starts = [out*s-pad//2 for out, s, pad in zip(coordinate[1:-1], stride, total)]
        slices = tuple(slice(max(0, start), min(n, start+k)) for start, k, n in zip(starts, kernel, x.shape[1:-1]))
        window = x[(coordinate[0], *slices, coordinate[-1])]
        predicted_tf = float(window.mean() if average else window.max())
        predicted_pt = float(window.sum()/math.prod(kernel) if average else max(float(window.max()), 0.))
        checks[case_id+'_native_TF_matches_reference'] = compare_arrays(tf_native, reference)['match']
        checks[case_id+'_native_PT_control_matches_reference'] = compare_arrays(canonical, reference)['match']
        checks[case_id+'_author_padding_chain_matches_saved_PT'] = compare_arrays(author_canonical, saved_pt)['match']
        checks[case_id+'_source_window_predicts_TF'] = bool(np.isclose(predicted_tf, saved_tf[coordinate], atol=1e-5, rtol=1e-5))
        checks[case_id+'_zero_padding_predicts_PT'] = bool(np.isclose(predicted_pt, saved_pt[coordinate], atol=1e-5, rtol=1e-5))
        output = OUT / 'diagnostic_arrays' / (case_id + '.npz'); output.parent.mkdir(exist_ok=True)
        np.savez(output, input=x, reference=reference, saved_tf=saved_tf, saved_pt=saved_pt, native_tf=tf_native, native_pt_control=canonical, reconstructed_author_target=author_canonical)
        results.append({'case_id':case_id, 'operator':task['abstract_op'], 'total_same_padding':total,
                        'coordinate':list(coordinate), 'valid_source_window':window.tolist(), 'kernel_volume':math.prod(kernel),
                        'source_window_elements':window.size, 'observed_TF':float(saved_tf[coordinate]), 'observed_PT':float(saved_pt[coordinate]),
                        'window_prediction_TF':predicted_tf, 'zero_padding_prediction_PT':predicted_pt,
                        'diagnosis':'upstream_conversion_average_padding_divisor' if average else 'upstream_conversion_explicit_zero_padding_for_negative_maximum',
                        'classification':'conversion_component_semantics_not_framework_bug', 'arrays_file':str(output.relative_to(OUT)), 'arrays_sha256':sha(output)})
    task = next(t for t in tasks if t['case_id'] == 'task_013')
    with np.load(SUITE / task['arrays_file'], allow_pickle=False) as archive:
        x = archive['input'].copy(); reference = archive['reference'].copy()
    dim = int(task['source_inputs']['axis']); keepdim = task['source_inputs'].get('keepdims', False)
    raw = torch.max(torch.from_numpy(x), dim=dim, keepdim=keepdim)
    checks['ReduceMax_returns_values_and_indices'] = hasattr(raw, 'values') and hasattr(raw, 'indices')
    checks['ReduceMax_values_alone_match_reference_diagnostic_only'] = compare_arrays(raw.values.numpy(), reference)['match']
    # No output projection is inserted into the fixed-map method track.
    result = {'kind':'posthoc_native_diagnostic_controls_not_method_results', 'pooling':results,
              'reduce_max':{'case_id':'task_013','native_type':str(type(raw)), 'values_shape':list(raw.values.shape),'indices_shape':list(raw.indices.shape),
                            'fixed_track_limitation':'dim-specific torch.max returns two fields; the fixed single-call track disallows selecting .values or reselecting torch.amax',
                            'method_score_changed':False},
              'framework_versions':{'tensorflow':tf.__version__,'pytorch':torch.__version__},
              'source_hashes':{str(p.relative_to(WORK)):sha(p) for p in WORK.rglob('*.py') if p.name in ['same_pad2d.py','same_pad3d.py','avg_pool2d.py','avg_pool3d.py','max_pool2d.py','max_pool3d.py']},
              'checks':checks,'all_checks_pass':all(checks.values()),'new_model_requests':0,'new_framework_bug_claims':0,
              'native_diagnostic_calls':{'tensorflow_pooling':4,'pytorch_pooling':8,'pytorch_reduce_max':1},'Gandalf_modules_executed':False}
    write(OUT / 'native_controls.json', result)
    assert result['all_checks_pass'], [k for k,v in checks.items() if not v]
    print({'native_controls_complete':True,'checks':len(checks),'framework_bug_claims':0}, flush=True)


if __name__ == '__main__':
    main()
