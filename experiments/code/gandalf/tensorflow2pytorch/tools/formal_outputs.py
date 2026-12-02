"""Read-only output tree persistence/oracle, not an operator implementation."""
from __future__ import annotations
import numpy as np
from fixed_common import array_record, compare_arrays, digest


def freeze_output(value, leaves, key):
    """Persist every tensor leaf, including values and indices of torch namedtuples."""
    if isinstance(value,dict):
        children={str(k):freeze_output(v,leaves,key+'_'+str(i)) for i,(k,v) in enumerate(value.items())}
        return {'kind':'mapping','type':type(value).__module__+'.'+type(value).__name__,'items':children,'fingerprint':digest(children)}
    if isinstance(value,(list,tuple)):
        children=[freeze_output(v,leaves,key+'_'+str(i)) for i,v in enumerate(value)]
        return {'kind':'sequence','type':type(value).__module__+'.'+type(value).__name__,'items':children,'fingerprint':digest(children)}
    if hasattr(value,'detach'): value=value.detach().cpu().numpy()
    elif hasattr(value,'numpy'): value=value.numpy()
    array=np.asarray(value)
    if array.dtype.kind=='O': raise TypeError('Object array output cannot be safely persisted')
    leaves[key]=array.copy()
    return {'kind':'array','npz_key':key,**array_record(array)}


def compare_output(a,b):
    if isinstance(a,np.ndarray) and isinstance(b,np.ndarray): return compare_arrays(a,b)
    if type(a) is not type(b) or isinstance(a,np.ndarray) or isinstance(b,np.ndarray):
        return {'match':False,'reason':'output_structure_mismatch'}
    if isinstance(a,dict):
        if set(a)!=set(b): return {'match':False,'reason':'output_structure_mismatch'}
        results={k:compare_output(a[k],b[k]) for k in a}
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b): return {'match':False,'reason':'output_structure_mismatch'}
        results={str(i):compare_output(x,y) for i,(x,y) in enumerate(zip(a,b))}
    else:
        return compare_arrays(np.asarray(a),np.asarray(b))
    return {'match':all(r['match'] for r in results.values()),'reason':'recursive_output','items':results}


def verify_tree(record,archive):
    if record['kind']=='array':
        actual=array_record(archive[record['npz_key']])
        return all(record[k]==v for k,v in actual.items())
    children=record['items'].values() if isinstance(record['items'],dict) else record['items']
    return all(verify_tree(child,archive) for child in children) and record['fingerprint']==digest(record['items'])
