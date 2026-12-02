"""2025 paper's separate variance guidance, crash/NaN/inconsistency oracles."""
import numpy as np
from xamt_fuzzing import _flatten

def compare_outputs(outputs, errors=None, variance_threshold=0.1, crashed_libraries=()):
    if crashed_libraries and outputs: return {'kind':'crash','libraries':list(crashed_libraries),'crash_confirmed':True}
    if errors: return {'kind':'execution_error','details':dict(errors),'crash_confirmed':False}
    values=list(outputs.values()) if isinstance(outputs,dict) else list(outputs)
    try: flat=[_flatten(x) for x in values]
    except (TypeError,ValueError): return {'kind':'unsupported_output'}
    if flat and any(s!=flat[0][1] for _,s in flat[1:]): return {'kind':'structural_discrepancy'}
    arrays=[a for a,_ in flat]
    if len(arrays)<2: return {'kind':'insufficient_comparison'}
    if len({a.shape for a in arrays})>1: return {'kind':'structural_discrepancy'}
    masks=[np.isnan(a) for a in arrays]
    if any(not np.array_equal(masks[0],m) for m in masks[1:]): return {'kind':'nan_discrepancy'}
    if any(not np.array_equal(np.isinf(arrays[0]),np.isinf(a)) for a in arrays[1:]): return {'kind':'nonfinite_discrepancy'}
    def infsign(a):
        v=a[np.isinf(a)]
        return (np.signbit(v.real),np.signbit(v.imag))
    if any(any(not np.array_equal(x,y) for x,y in zip(infsign(arrays[0]),infsign(a))) for a in arrays[1:]): return {'kind':'nonfinite_discrepancy'}
    finite=np.logical_and.reduce([np.isfinite(a) for a in arrays])
    variance=float(np.mean(np.var(np.stack([a[finite] for a in arrays]),axis=0))) if finite.any() else 0.0
    return {'kind':'inconsistency' if variance>=variance_threshold else 'consistent','variance':variance,
            'threshold':variance_threshold,'note':'finite masked mean variance reduction is a documented reconstruction choice'}
