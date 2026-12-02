"""TensorFlow operator contracts implemented with PyTorch layout/composition rules.

This module never generates data. Params use source TensorFlow names and actual
frozen operands; conversions are explicit layout changes, not shape guesses.
Unsupported signatures fail rather than silently changing a test's meaning.
"""
from __future__ import annotations
import math
import numbers
import torch
import torch.nn.functional as F


def _pick(p, *names, default=None):
    for n in names:
        if n in p:
            return p[n]
    return default


def _tensor(value):
    if value is None:
        raise ValueError("A frozen source operand is required")
    return value if isinstance(value, torch.Tensor) else torch.as_tensor(value)


def _list(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, 'tolist'):
        return value.tolist()
    return value


def _integer(value):
    value = _list(value)
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Expected integral source parameter, got {value!r}")
    return int(value)


def _format(p, rank):
    default = {1:'NWC', 2:'NHWC', 3:'NDHWC'}[rank]
    fmt = _pick(p, 'data_format', default=default) or default
    fmt = str(fmt).upper()
    if fmt not in {default, {1:'NCW', 2:'NCHW', 3:'NCDHW'}[rank]}:
        raise ValueError(f"Unsupported source data_format {fmt}")
    return fmt


def _channels_last(fmt):
    return fmt in {'NWC','NHWC','NDHWC'}


def _to_cf(x, rank, fmt):
    if x.ndim != rank + 2:
        raise ValueError(f"Expected rank{rank+2} source tensor")
    if _channels_last(fmt):
        return torch.permute(x, (0, rank+1, *range(1, rank+1)))
    return x


def _from_cf(x, rank, fmt):
    return torch.permute(x, (0, *range(2, rank+2), 1)) if _channels_last(fmt) else x


def _spatial(value, rank, fmt, name, default=1):
    value = _list(default if value is None else value)
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        out = [int(value)] * rank
    elif isinstance(value, (list, tuple)):
        v = [_integer(a) for a in value]
        if len(v) == rank:
            out = v
        elif len(v) == rank+2:
            nonspatial = (v[0],v[-1]) if _channels_last(fmt) else (v[0],v[1])
            if nonspatial != (1,1):
                raise ValueError(f"{name}: batch/channel operations are outside shared domain")
            out = v[1:-1] if _channels_last(fmt) else v[2:]
        else:
            raise ValueError(f"{name}: expected scalar, {rank} or {rank+2} entries")
    else:
        raise ValueError(f"{name}: invalid parameter encoding")
    if any(a <= 0 for a in out):
        raise ValueError(f"{name}: entries must be positive")
    return tuple(out)


def _padding_mode(p):
    mode = str(_pick(p, 'padding', default='VALID')).upper()
    if mode not in {'VALID','SAME'}:
        raise ValueError('Only explicit shared SAME/VALID contracts are enabled')
    return mode


def _same_pads(spatial, kernel, strides, dilations):
    pairs = []
    for n,k,s,d in zip(spatial,kernel,strides,dilations):
        effective = (k-1)*d+1
        total = max((math.ceil(n/s)-1)*s+effective-n,0)
        pairs.append((total//2,total-total//2))
    return pairs


def _torch_pads(pairs):
    return tuple(v for pair in reversed(pairs) for v in pair)


def _input(p):
    return _tensor(_pick(p,'input','x','value','tensor'))


def _convolution(api, p, rank, transpose=False, depthwise=False):
    x = _input(p);w = _tensor(_pick(p,'filters','filter','weight'))
    fmt = _format(p,rank);xcf = _to_cf(x,rank,fmt)
    if not x.is_floating_point() or w.dtype != x.dtype:
        raise ValueError('Shared convolution domain requires matching floating input/filter dtypes')
    if w.ndim != rank+2:
        raise ValueError('Filter spatial/channel rank mismatch')
    strides = _spatial(_pick(p,'strides','stride'),rank,fmt,'strides')
    dilation_value = _pick(p,'dilations','dilation',default=1)
    if api == 'tf.nn.atrous_conv2d':
        strides = (1,1)
        dilation_value = _pick(p,'rate',default=1)
    dilations = _spatial(dilation_value,rank,fmt,'dilations')
    mode = _padding_mode(p);kernel = tuple(int(a) for a in w.shape[:rank])
    if any(n <= 0 for n in xcf.shape[2:]):
        raise ValueError('Zero spatial dimensions are outside this convolution bridge')
    groups = 1
    if depthwise:
        cin,mult = int(w.shape[-2]),int(w.shape[-1])
        if cin != xcf.shape[1]:
            raise ValueError('Depthwise source input/filter channel mismatch')
        weight = torch.permute(w,(rank,rank+1,*range(rank))).reshape(cin*mult,1,*kernel)
        groups = cin
    else:
        # Forward filters: spatial...,in,out. Transposed: spatial...,out,in.
        weight = torch.permute(w,(rank+1,rank,*range(rank)))
        expected_cin = int(weight.shape[0] if transpose else weight.shape[1])
        if transpose:
            if expected_cin != xcf.shape[1]:
                raise ValueError('Source transpose input/filter channel mismatch')
        else:
            if expected_cin<=0 or xcf.shape[1]%expected_cin:
                raise ValueError('Source input channels must divide filter input channels')
            groups = xcf.shape[1]//expected_cin
            if weight.shape[0]%groups:
                raise ValueError('Source grouped output channels must divide the inferred groups')
            if rank==3 and groups!=1:
                raise ValueError('Shared TF Conv3D contract requires matching input/filter channels (groups=1)')
    if transpose:
        desired = [_integer(a) for a in _list(_pick(p,'output_shape'))]
        if len(desired) != rank+2:
            raise ValueError('Source output_shape rank mismatch')
        n,c = (desired[0],desired[-1]) if _channels_last(fmt) else (desired[0],desired[1])
        spatial = desired[1:-1] if _channels_last(fmt) else desired[2:]
        if n != xcf.shape[0] or c != weight.shape[1] or any(a <= 0 for a in spatial):
            raise ValueError('Source output_shape batch/channel/spatial mismatch')
        effective = [(k-1)*d+1 for k,d in zip(kernel,dilations)]
        base = [(n-1)*s+k for n,s,k in zip(xcf.shape[2:],strides,effective)]
        crop=[];extra=[]
        for inp,wanted,raw,s in zip(xcf.shape[2:],spatial,base,strides):
            if mode == 'VALID':
                if not raw <= wanted < raw+s:
                    raise ValueError('Invalid VALID transpose output_shape')
                crop.append((0,0));extra.append(wanted-raw)
            else:
                if math.ceil(wanted/s) != inp:
                    raise ValueError('Invalid SAME transpose output_shape')
                total = max(raw-wanted,0)
                crop.append((total//2,total-total//2));extra.append(max(wanted-raw,0))
        operation = {1:F.conv_transpose1d,2:F.conv_transpose2d,3:F.conv_transpose3d}[rank]
        y = operation(xcf,weight,bias=None,stride=strides,padding=0,output_padding=tuple(extra),groups=1,dilation=dilations)
        slices = (slice(None),slice(None),*[slice(a,y.shape[j+2]-b) for j,(a,b) in enumerate(crop)])
        y = y[slices]
        if tuple(y.shape[2:]) != tuple(spatial):
            raise ValueError('Transposed output_shape was not realized')
    else:
        effective = tuple((k-1)*d+1 for k,d in zip(kernel,dilations))
        output_spatial = tuple((n-k)//s+1 for n,k,s in zip(xcf.shape[2:],effective,strides)) if mode=='VALID' else tuple(math.ceil(n/s) for n,s in zip(xcf.shape[2:],strides))
        if any(n<0 for n in output_spatial):
            raise ValueError('Negative source convolution output size')
        if any(n==0 for n in output_spatial):
            # No valid windows exists for any input values in this signature.
            # TF supports this complete empty-domain result, native Torch conv
            # does not; do not change the kernel/input or introduce fake cells.
            y=torch.empty((xcf.shape[0],weight.shape[0],*output_spatial),dtype=x.dtype,device=x.device)
            return _from_cf(y,rank,fmt)
        if mode == 'SAME':
            pads = _same_pads(xcf.shape[2:],kernel,strides,dilations)
            if any(a or b for a,b in pads):
                xcf = F.pad(xcf,_torch_pads(pads),mode='constant',value=0)
        operation = {1:F.conv1d,2:F.conv2d,3:F.conv3d}[rank]
        y = operation(xcf,weight,bias=None,stride=strides,padding=0,dilation=dilations,groups=groups)
    return _from_cf(y,rank,fmt)


def _pool(api,p,rank,average):
    x = _input(p);fmt = _format(p,rank);xcf = _to_cf(x,rank,fmt)
    kernel = _spatial(_pick(p,'ksize','kernel_size'),rank,fmt,'ksize')
    strides = _spatial(_pick(p,'strides','stride'),rank,fmt,'strides')
    mode = _padding_mode(p)
    pairs = _same_pads(xcf.shape[2:],kernel,strides,(1,)*rank) if mode=='SAME' else [(0,0)]*rank
    has_pad = any(a or b for a,b in pairs)
    if average:
        if not x.is_floating_point():
            raise ValueError('Shared avg-pool bridge requires floating source input')
        operation = {2:F.avg_pool2d,3:F.avg_pool3d}[rank]
        if has_pad:
            # Explicit zero padding is excluded from the mean denominator.
            mask = torch.ones((1,1,*xcf.shape[2:]),dtype=x.dtype,device=x.device)
            padded = F.pad(xcf,_torch_pads(pairs),value=0)
            valid = F.pad(mask,_torch_pads(pairs),value=0)
            y = operation(padded,kernel,strides,padding=0,ceil_mode=False,count_include_pad=True)
            count_fraction = operation(valid,kernel,strides,padding=0,ceil_mode=False,count_include_pad=True)
            y = y/count_fraction
        else:
            y = operation(xcf,kernel,strides,padding=0,ceil_mode=False,count_include_pad=True)
    else:
        operation = {2:F.max_pool2d,3:F.max_pool3d}[rank]
        if has_pad:
            fill = float('-inf') if x.is_floating_point() else torch.iinfo(x.dtype).min
            xcf = F.pad(xcf,_torch_pads(pairs),value=fill)
        y = operation(xcf,kernel,strides,padding=0,ceil_mode=False)
    return _from_cf(y,rank,fmt)


def _depth_space(api,p):
    x = _input(p);fmt = _format(p,2);b = _integer(_pick(p,'block_size'))
    if b < 2:
        raise ValueError('TensorFlow depth/space shared block_size must be >=2')
    nhwc = x if _channels_last(fmt) else torch.permute(x,(0,2,3,1))
    if nhwc.ndim != 4:
        raise ValueError('Depth/space expects rank-four source tensor')
    n,h,w,c = nhwc.shape
    if api == 'tf.nn.depth_to_space':
        if c%(b*b):raise ValueError('Input channels are not divisible by block_size squared')
        oc = c//(b*b)
        # TF DCR: bY,bX,outC, NOT PyTorch pixel_shuffle's outC,bY,bX.
        y = torch.permute(nhwc.reshape(n,h,w,b,b,oc),(0,1,3,2,4,5)).reshape(n,h*b,w*b,oc)
    else:
        if h%b or w%b:raise ValueError('Input spatial extents must divide block_size')
        y = torch.permute(nhwc.reshape(n,h//b,b,w//b,b,c),(0,1,3,2,4,5)).reshape(n,h//b,w//b,c*b*b)
    return y if _channels_last(fmt) else torch.permute(y,(0,3,1,2))


def _pad(p):
    x = _input(p);pairs = _list(_pick(p,'paddings'))
    if not isinstance(pairs,(list,tuple)) or len(pairs)!=x.ndim:
        raise ValueError('Source paddings must contain one pair per axis')
    pairs = [tuple(_integer(a) for a in v) for v in pairs]
    if any(len(v)!=2 or min(v)<0 for v in pairs):
        raise ValueError('Source padding pairs must be nonnegative')
    mode = str(_pick(p,'mode',default='CONSTANT')).upper()
    if mode=='CONSTANT':
        value = _list(_pick(p,'constant_values',default=0))
        if isinstance(value,(list,tuple,dict)):
            raise ValueError('Source constant_values must be scalar')
        if not x.is_floating_point() and not x.is_complex() and isinstance(value,numbers.Real) and int(value)!=value:
            raise ValueError('Nonintegral constant_values cannot silently narrow to integer source dtype')
        # torch.full keeps int64 values exact, unlike a float-only pad argument.
        shape = tuple(n+a+b for n,(a,b) in zip(x.shape,pairs))
        out = torch.full(shape,value,dtype=x.dtype,device=x.device)
        central = tuple(slice(a,a+n) for n,(a,b) in zip(x.shape,pairs))
        out[central] = x
        return out
    if mode not in {'REFLECT','SYMMETRIC'}:
        raise ValueError('Unsupported source padding mode')
    y=x
    for axis,(before,after) in enumerate(pairs):
        n=x.shape[axis]
        limit = n-1 if mode=='REFLECT' else n
        if max(before,after)>limit and (before or after):
            raise ValueError(f'{mode} padding exceeds source dimension contract')
        indices=torch.arange(-before,n+after,dtype=torch.int64,device=x.device)
        if mode=='REFLECT':
            indices=torch.where(indices<0,-indices,indices)
            indices=torch.where(indices>=n,2*n-2-indices,indices)
        else:
            indices=torch.where(indices<0,-indices-1,indices)
            indices=torch.where(indices>=n,2*n-1-indices,indices)
        y=torch.index_select(y,axis,indices)
    return y


def _frame(p):
    x=_tensor(_pick(p,'signal','input','x'))
    length=_integer(_pick(p,'frame_length'));step=_integer(_pick(p,'frame_step'))
    axis=_integer(_pick(p,'axis',default=-1))
    if length<=0 or step<=0:raise ValueError('Source frame_length/frame_step must be positive')
    if not -x.ndim<=axis<x.ndim:raise ValueError('Source frame axis out of range')
    axis%=x.ndim;n=x.shape[axis]
    pad_end=bool(_pick(p,'pad_end',default=False))
    frames=math.ceil(n/step) if pad_end else max(0,1+(n-length)//step)
    if frames==0:
        return torch.empty((*x.shape[:axis],0,length,*x.shape[axis+1:]),dtype=x.dtype,device=x.device)
    if pad_end:
        extra=max((frames-1)*step+length-n,0)
        if extra:
            pairs=[(0,0)]*x.ndim;pairs[axis]=(0,extra)
            x=_pad({'tensor':x,'paddings':pairs,'mode':'CONSTANT','constant_values':_pick(p,'pad_value',default=0)})
    out=x.unfold(axis,length,step)
    order=list(range(x.ndim));order.insert(axis+1,x.ndim)
    return torch.permute(out,tuple(order))


def _leaky_relu(p):
    x=_input(p);alpha=float(_list(_pick(p,'alpha',default=0.2)))
    if not math.isfinite(alpha) or not 0<=alpha<=1:
        raise ValueError('Shared leaky-ReLU bridge enables finite alpha in [0,1]')
    if x.dtype in {torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8}:
        # This is TensorFlow's own public wrapper conversion, not a workaround.
        x=x.to(torch.float32)
    if not x.is_floating_point():raise ValueError('Unsupported source leaky-ReLU dtype')
    return F.leaky_relu(x,negative_slope=alpha)


_CONV={'tf.nn.conv1d':(1,False,False),'tf.nn.conv2d':(2,False,False),'tf.nn.conv3d':(3,False,False),
       'tf.nn.atrous_conv2d':(2,False,False),'tf.nn.depthwise_conv2d':(2,False,True),
       'tf.nn.conv1d_transpose':(1,True,False),'tf.nn.conv2d_transpose':(2,True,False),'tf.nn.conv3d_transpose':(3,True,False)}
_POOL={'tf.nn.avg_pool':(2,True),'tf.nn.avg_pool2d':(2,True),'tf.nn.avg_pool3d':(3,True),
       'tf.nn.max_pool':(2,False),'tf.nn.max_pool2d':(2,False),'tf.nn.max_pool3d':(3,False)}
SUPPORTED_APIS=frozenset((*_CONV,*_POOL,'tf.nn.depth_to_space','tf.nn.space_to_depth','tf.roll','tf.pad','tf.signal.frame','tf.nn.leaky_relu'))


def dispatch(source_api,params):
    if source_api in _CONV:
        rank,transpose,depthwise = _CONV[source_api]
        return _convolution(source_api,params,rank,transpose,depthwise)
    if source_api in _POOL:
        rank,average = _POOL[source_api]
        return _pool(source_api,params,rank,average)
    if source_api in {'tf.nn.depth_to_space','tf.nn.space_to_depth'}:
        return _depth_space(source_api,params)
    if source_api=='tf.pad':return _pad(params)
    if source_api=='tf.signal.frame':return _frame(params)
    if source_api=='tf.nn.leaky_relu':return _leaky_relu(params)
    if source_api=='tf.roll':
        x=_input(params);shift=_list(_pick(params,'shift'));axis=_list(_pick(params,'axis'))
        shifts=tuple(_integer(v) for v in shift) if isinstance(shift,(list,tuple)) else (_integer(shift),)
        axes=tuple(_integer(v) for v in axis) if isinstance(axis,(list,tuple)) else (_integer(axis),)
        if len(shifts)!=len(axes):raise ValueError('Source shift and axis arities must agree')
        if any(a < -x.ndim or a>=x.ndim for a in axes):raise ValueError('Source roll axis out of range')
        return torch.roll(x,shifts=shifts,dims=axes)
    raise ValueError(f'Unsupported legacy layout source API: {source_api}')


MAPPING_DETAILS={}
for api,(rank,trans,depth) in _CONV.items():
    name=f'conv_transpose{rank}d' if trans else f'conv{rank}d'
    MAPPING_DETAILS[api]={'principal':f'torch.nn.functional.{name}',
        'conditions':['floating matching operand dtypes','source rank/format and filter channels agree','SAME/VALID only','forward1d/2d groups inferred from source Cin/filterCin with exact divisibility; Conv3D/transpose groups=1','source batch/channel stride/dilation=1','nonnegative source output window counts; zero-window result only after channel-domain checks'],
        'parameter_layout':f'Convert source channel-last rank{rank+2} to channel-first; spatial filter IO/OI to native OI/IO; explicit asymmetric SAME padding/cropping from effective kernel and source output_shape.',
        'output':'Restore original source data_format and exact requested transpose output_shape.'}
for api,(rank,average) in _POOL.items():
    MAPPING_DETAILS[api]={'principal':f'torch.nn.functional.{"avg" if average else "max"}_pool{rank}d',
        'conditions':['SAME/VALID only','positive spatial ksize/strides','batch/channel ksize and stride=1','underlying CPU dtype supported; no dtype workaround'],
        'parameter_layout':'Convert source data_format; compute SAME leading/trailing pads separately. Average excludes padded cells through Torch valid-count composition; max pads with dtype lower bound.',
        'output':'Restore source logical layout; no ceil/symmetric-padding approximation.'}
for api in ['tf.nn.depth_to_space','tf.nn.space_to_depth']:
    MAPPING_DETAILS[api]={'principal':'torch.permute','conditions':['rank4 NHWC/NCHW only','block_size>=2','exact divisibility; no NCHW_VECT_C'],
        'parameter_layout':'reshape+permute using TensorFlow DCR (block_y,block_x,output_channel) order; never direct multi-channel pixel_shuffle/unshuffle.',
        'output':'Source data_format with exact depth/spatial exchange; includes empty batch.'}
MAPPING_DETAILS['tf.roll']={'principal':'torch.roll','conditions':['source shift/axis integral scalar or equal-length vector','axis in source rank; repeated axes allowed'],
    'parameter_layout':'shift→shifts, axis→dims; preserve order, negative/repeated axes and original data.',
    'output':'Same shape/dtype/layout as source.'}
MAPPING_DETAILS['tf.pad']={'principal':'torch.index_select',
    'conditions':['numeric/bool Torch-supported input dtype','nonnegative [rank,2] paddings','REFLECT pad<axis size; SYMMETRIC pad<=axis size','CONSTANT scalar compatible with source dtype'],
    'parameter_layout':'Full-axis mirror-index selection preserves edge-inclusive SYMMETRIC vs edge-exclusive REFLECT; CONSTANT full+copy keeps int64 fill exact.',
    'output':'Source shape extended by the requested leading/trailing pad on every axis; same dtype.'}
MAPPING_DETAILS['tf.signal.frame']={'principal':'torch.Tensor.unfold',
    'conditions':['numeric/bool Torch-supported source dtype','positive integral frame_length/frame_step','valid source axis','compatible pad_value'],
    'parameter_layout':'axis normalization; pad_end adds constant source-typed cells only after final axis sample, ceil(N/frame_step) frames; unfold last length axis moved next to frames axis.',
    'output':'Source prefix+[num_frames,frame_length]+suffix, including exact empty-frame shape.'}
MAPPING_DETAILS['tf.nn.leaky_relu']={'principal':'torch.nn.functional.leaky_relu',
    'conditions':['finite alpha in [0,1]','floating source dtype or source integer types publicly cast by TensorFlow to float32','no bool/complex inputs'],
    'parameter_layout':'alpha→negative_slope; TensorFlow public wrapper integer conversion is reproduced explicitly.',
    'output':'Same shape; original floating dtype or TensorFlow-defined float32 output for integer source.'}
