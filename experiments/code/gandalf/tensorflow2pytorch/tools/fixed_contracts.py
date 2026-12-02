"""Neutral fixture schema -> existing native operator parameter schema (data only)."""
from __future__ import annotations
import math


def contract(seed, alias):
    p = seed['case']['inputs']
    desc = [(k,v) for k,v in p.items() if isinstance(v,dict) and 'shape' in v]
    if len(desc) != 1: return None, 'first_wave_requires_one_tensor'
    key, x = desc[0]; shape = x['shape']; rank = len(shape)
    if x.get('dtype', 'float32') != 'float32': return None, 'first_wave_float32_only'
    if not shape or any(n <= 0 for n in shape): return None, 'first_wave_nonempty_nonscalar'
    if math.prod(shape) > 1000000: return None, 'tensor_size_cap'
    op = alias['abstract_op']; group = alias['group']; params = {}; layout = False
    evidence = {'input_shape': 'native input_shape excludes batch axis 0', 'params': {}}
    if group == 'pooling':
        fmt = p.get('data_format', 'NDHWC' if rank == 5 else 'NHWC')
        if fmt not in ('NHWC','NDHWC'): return None, 'first_wave_channel_last_source'
        dims = rank - 2
        def spatial(value):
            if isinstance(value, int): return [value]*dims
            if len(value) == rank:
                if value[0] != 1 or value[-1] != 1: raise ValueError('native_spatial_pool_cannot_pool_batch_or_channels')
                return value[1:-1]
            if len(value) != dims: raise ValueError('pool_parameter_rank')
            return list(value)
        try: params = {'pool_size': spatial(p['ksize']), 'stride': spatial(p['strides']), 'padding': p['padding'].lower()}
        except ValueError as e: return None, str(e)
        layout = True
        evidence['params'] = {'pool_size': 'source ksize spatial components', 'stride': 'source strides spatial components', 'padding': 'source padding lowercase'}
    elif op.startswith('Reduce'):
        axis = p.get('axis')
        if not isinstance(axis, int): return None, 'first_wave_scalar_reduction_axis'
        params = {'dim': axis % rank, 'keep_dims': p.get('keepdims', False), 'tensor_space': max(3,rank)}
        layout = rank >= 3
        evidence['params'] = {'dim': 'source axis modulo input rank', 'keep_dims': 'source keepdims default false', 'tensor_space': 'native valid tensor-space rank, max(3,input rank)'}
    elif op in ('Argmax', 'Argmin'):
        params = {'dim': p.get('axis',0) % rank, 'channel_stay': False}
        evidence['params'] = {'dim': 'source axis modulo input rank', 'channel_stay': 'false: direct canonical axis, no hidden layout transform'}
    elif op in ('ELU','LeakyReLU'):
        params = {'alpha': p.get('alpha', 1.0 if op == 'ELU' else .2)}
        evidence['params'] = {'alpha': 'source alpha or documented TF default'}
    elif op == 'Softmax':
        params = {'dim': p.get('axis',-1)}
        evidence['params'] = {'dim': 'source axis default -1'}
    elif op == 'Tile':
        if p['multiples'][0] != 1: return None, 'native_tile_preserves_batch'
        params = {'multiples': p['multiples'][1:], 'tensor_space': max(3,rank)}
        layout = rank >= 3
        evidence['params'] = {'multiples': 'source multiples excluding batch=1', 'tensor_space': 'max(3,input rank)'}
    elif op == 'Reshape':
        if p['shape'][0] != shape[0]: return None, 'native_reshape_preserves_batch'
        params = {'output_shape':p['shape'][1:], 'tensor_space':max(3,rank)}
    elif op == 'Transpose':
        perm = p.get('perm',list(reversed(range(rank))))
        if perm[0] != 0: return None, 'native_transpose_preserves_batch_axis'
        params = {'output_shape':perm,'tensor_space':max(3,rank)}
    return {'abstract_op':op, 'group':group, 'input_key':key, 'source_inputs':p,
            'gandalf_params':params, 'gandalf_input_shape':shape[1:], 'gandalf_channel_transport':layout,
            'schema_evidence': evidence}, None
