"""Ten ordinary-input correspondence checks, separate from primary migration counts."""
import numpy as np
from xamt_fuzzing import _flatten

def validate_pair(source_call, target_call, input_factory, *, count=10, atol=0.001):
    trials=[]
    for i in range(count):
        try:
            logical=input_factory(i)
            a,sa=_flatten(source_call(logical))
            b,sb=_flatten(target_call(logical))
            valid=sa==sb and np.isfinite(a).all() and np.isfinite(b).all()
            delta=float(np.max(np.abs(a-b))) if valid and a.size else (0.0 if valid else None)
            passed=valid and delta<atol
            trials.append({'index':i,'passed':bool(passed),'max_absolute_difference':delta})
        except Exception as exc:
            trials.append({'index':i,'passed':False,'exception_type':type(exc).__name__})
    return {'passed':all(t['passed'] for t in trials),'trials':trials,'count':count,'absolute_threshold_strict':atol}
