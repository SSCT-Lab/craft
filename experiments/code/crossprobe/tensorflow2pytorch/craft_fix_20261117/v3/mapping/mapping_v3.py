"""Versioned source-semantic numeric mappings. Runtime uses only PyTorch.

No fixtures, reference outputs, TensorFlow, network, or random sampling are used.
Parameters are source parameter names with frozen concrete tensors; this module
must not materialize shape descriptors or alter source inputs in place.
"""
from __future__ import annotations
import math
import torch


def pick(p, *names):
    for name in names:
        if name in p:
            return p[name]
    raise TypeError('Missing source parameter: '+ '/'.join(names))


def dtype(value, default=torch.float32):
    if value is None:
        return default
    if isinstance(value, torch.dtype):
        return value
    token=str(value).replace("<dtype: '", '').replace("'>", '').split('.')[-1]
    result=getattr(torch, token, None)
    if not isinstance(result, torch.dtype):
        raise TypeError('No shared dtype: '+token)
    return result


def ints(v):
    if isinstance(v, torch.Tensor):
        return [int(i) for i in v.reshape(-1).tolist()]
    return [int(i) for i in v]


def tf_norm(x, order='euclidean', axis=None, keepdims=False):
    matrix_axes=isinstance(axis,(tuple,list,torch.Tensor)) and len(ints(axis))==2
    if order=='fro' and not matrix_axes:raise ValueError('TF Frobenius norm requires two matrix axes')
    if isinstance(order,(int,float)) and order<=0:raise ValueError('TF norm requires positive order')
    if matrix_axes and order not in ('euclidean','fro',1,2,float('inf')):raise ValueError('unsupported TF matrix norm order')
    if axis is None:
        o=2 if order in ('euclidean','fro') else order
        r=torch.linalg.vector_norm(x.reshape(-1), ord=o)
        return r.reshape([1]*x.dim()) if keepdims else r
    axes=ints(axis) if isinstance(axis,(tuple,list,torch.Tensor)) else int(axis)
    if isinstance(axes,list) and len(axes)==2:
        o='fro' if order == 'euclidean' else order
        return torch.linalg.matrix_norm(x,ord=o,dim=tuple(axes),keepdim=keepdims)
    if isinstance(axes,list):
        if len(axes)!=1:raise ValueError('invalid norm axes')
        axes=axes[0]
    return torch.linalg.vector_norm(x,ord=(2 if order=='euclidean' else order),dim=axes,keepdim=keepdims)


def dct_tensor(x, transform_type=2, n=None, axis=-1, norm=None):
    if x.dtype not in (torch.float32,torch.float64) or x.dim()<1:
        raise TypeError('DCT shared domain is float32/float64 rank>=1')
    if axis != -1 or transform_type not in (1,2,3,4) or norm not in (None,'ortho'):
        raise ValueError('unsupported DCT axis/type/norm')
    if transform_type==1 and (norm is not None or x.shape[-1]<2):
        raise ValueError('DCT-I requires length>=2 and norm=None')
    size=x.shape[-1] if n is None else int(n)
    if size<1:raise ValueError('DCT length must be positive')
    if size<x.shape[-1]:x=x[..., :size]
    elif size>x.shape[-1]:x=torch.nn.functional.pad(x,(0,size-x.shape[-1]))
    # Direct cosine matrices implement the documented transform, not an IFFT
    # with an accidentally normalized inverse. Internal double precision keeps
    # small-transform cancellation stable; the public dtype is retained.
    work=x.to(torch.float64); j=torch.arange(size,dtype=torch.float64,device=x.device)
    k=j[:,None]
    if transform_type==1:
        if size<2:raise ValueError('DCT-I length>=2')
        weights=torch.full((size,),2.,dtype=work.dtype,device=x.device)
        weights[0]=weights[-1]=1.
        matrix=torch.cos(math.pi/(size-1)*k*j)*weights
    elif transform_type==2:
        matrix=2*torch.cos(math.pi/size*k*(j+.5))
        if norm=='ortho':
            weights=torch.full((size,),math.sqrt(1/(2*size)),dtype=work.dtype,device=x.device)
            weights[0]=1/(2*math.sqrt(size));matrix=matrix*weights[:,None]
    elif transform_type==3:
        matrix=2*torch.cos(math.pi/size*(k+.5)*j)
        matrix[:,0]=1.
        if norm=='ortho':
            matrix=matrix*math.sqrt(1/(2*size));matrix[:,0]=1/math.sqrt(size)
    else:
        matrix=2*torch.cos(math.pi/size*(k+.5)*(j+.5))
        if norm=='ortho':matrix=matrix*math.sqrt(1/(2*size))
    return torch.matmul(work,matrix.transpose(-1,-2)).to(x.dtype)


def matrix_log(x):
    if x.dtype not in (torch.complex64,torch.complex128) or x.dim()<2 or x.shape[-1]!=x.shape[-2]:
        raise ValueError('logm domain is batches of square complex matrices')
    if x.numel()==0:return x.clone()
    eig,vec=torch.linalg.eig(x)
    if not torch.isfinite(eig).all() or torch.any(eig==0):
        raise ValueError('principal logm requires finite nonzero eigenvalues')
    threshold=1e4 if x.dtype==torch.complex64 else 1e8
    if torch.any(torch.linalg.cond(vec)>threshold):
        raise ValueError('eigendecomposition logm rejects defective/ill-conditioned eigenbasis')
    return (vec @ torch.diag_embed(torch.log(eig)) @ torch.linalg.inv(vec)).to(x.dtype)


def tridiagonal_matmul(diagonals, rhs, fmt='compact'):
    if rhs.dim()<2:raise ValueError('rhs must be matrix-shaped')
    m=rhs.shape[-2]
    if fmt=='sequence':superdiag,maindiag,subdiag=diagonals
    elif fmt=='compact':
        if diagonals.shape[-2]!=3:raise ValueError('compact tridiagonal needs3 rows')
        superdiag,maindiag,subdiag=diagonals.unbind(-2)
    elif fmt=='matrix':
        if tuple(diagonals.shape[-2:])!=(m,m):raise ValueError('square diagonal matrix required')
        maindiag=torch.diagonal(diagonals,dim1=-2,dim2=-1)
        superdiag=torch.nn.functional.pad(torch.diagonal(diagonals,offset=1,dim1=-2,dim2=-1),(0,1))
        subdiag=torch.nn.functional.pad(torch.diagonal(diagonals,offset=-1,dim1=-2,dim2=-1),(1,0))
    else:raise ValueError('unsupported tridiagonal format')
    if any(v.dtype!=rhs.dtype or v.shape[-1]!=m for v in (superdiag,maindiag,subdiag)):
        raise ValueError('tridiagonal shape/dtype mismatch')
    result=maindiag[..., :,None]*rhs
    if m:
        upper=superdiag[..., :-1,None]*rhs[..., 1:,:]
        lower=subdiag[..., 1:,None]*rhs[..., :-1,:]
        result=result+torch.nn.functional.pad(upper,(0,0,0,1))+torch.nn.functional.pad(lower,(0,0,1,0))
    return result


def mel_matrix(p):
    count=int(p.get('num_mel_bins',20));bins=int(p.get('num_spectrogram_bins',129))
    rate=float(p.get('sample_rate',8000));lower=float(p.get('lower_edge_hertz',125.));upper=float(p.get('upper_edge_hertz',3800.))
    dt=dtype(p.get('dtype'))
    if dt not in (torch.float32,torch.float64) or count<=0 or bins<=0 or not 0<=lower<upper<=rate/2 or rate<=0:
        raise ValueError('invalid shared mel filterbank parameters')
    def mel(v):return 1127.*torch.log(1.+v/700.)
    freq=torch.linspace(0.,rate/2,bins,dtype=dt)[1:]
    edges=torch.linspace(mel(torch.tensor(lower,dtype=dt)),mel(torch.tensor(upper,dtype=dt)),count+2,dtype=dt)
    mel_freq=mel(freq)[:,None]
    low=(mel_freq-edges[:-2])/(edges[1:-1]-edges[:-2])
    high=(edges[2:]-mel_freq)/(edges[2:]-edges[1:-1])
    return torch.nn.functional.pad(torch.maximum(torch.minimum(low,high),torch.zeros((),dtype=dt)),(0,0,1,0))


def regularized_beta(a,b,x):
    ref=next((t for t in (a,b,x) if isinstance(t,torch.Tensor)),None)
    dt=ref.dtype if ref is not None else torch.float32; device=ref.device if ref is not None else None
    if dt not in (torch.float32,torch.float64):raise TypeError('betainc supports float32/float64')
    a,b,x=torch.broadcast_tensors(*(torch.as_tensor(t,dtype=dt,device=device).to(torch.float64) for t in (a,b,x)))
    if torch.any((a==0)|(b==0)):raise ValueError('zero beta-shape boundary is not validated')
    valid=(a>0)&(b>0)&(x>=0)&(x<=1)&torch.isfinite(a)&torch.isfinite(b)&torch.isfinite(x)
    aa=torch.where(valid,a,torch.ones_like(a));bb=torch.where(valid,b,torch.ones_like(b))
    xx=torch.where(valid,x,torch.full_like(x,.5));interior=(xx>0)&(xx<1)
    flip=xx>=(aa+1)/(aa+bb+2)
    ap=torch.where(flip,bb,aa);bp=torch.where(flip,aa,bb);z=torch.where(flip,1-xx,xx)
    z=torch.where(interior,z,torch.full_like(z,.5))
    # Modified Lentz continued fraction for incomplete beta; all tensor paths
    # are evaluated on the original values, never randomly regenerated.
    tiny=1e-300
    def safe(v):return torch.where(v.abs()<tiny,torch.full_like(v,tiny),v)
    qab=ap+bp;qap=ap+1;qam=ap-1
    c=torch.ones_like(z);d=1/safe(1-qab*z/qap);h=d
    for m in range(1,513):
        m2=2*m;coef=m*(bp-m)*z/((qam+m2)*(ap+m2))
        d=1/safe(1+coef*d);c=safe(1+coef/c);h=h*d*c
        coef=-(ap+m)*(qab+m)*z/((ap+m2)*(qap+m2))
        d=1/safe(1+coef*d);c=safe(1+coef/c);delta=d*c;h=h*delta
        if torch.all((delta-1).abs()<2e-14):break
    else:raise ValueError('betainc continued fraction failed to converge')
    front=torch.exp(torch.lgamma(ap+bp)-torch.lgamma(ap)-torch.lgamma(bp)+ap*torch.log(z)+bp*torch.log1p(-z))
    value=front*h/ap;value=torch.where(flip,1-value,value)
    if torch.any(valid&interior&(~torch.isfinite(value)|(value < -1e-12)|(value > 1+1e-12))):
        raise ValueError('betainc numerical convergence is outside the validated finite-probability domain')
    value=torch.where(x==0,torch.zeros_like(value),torch.where(x==1,torch.ones_like(value),value))
    return torch.where(valid,value,torch.full_like(value,float('nan'))).to(dt)


def segmented(data, ids, mean=False):
    # TF accepts explicit Python integer lists as TensorLike segment_ids.
    # Materialize only these already-fixed values: never sample, round or cast
    # floating/bool/nested lists into valid indices.
    if isinstance(ids,list):
        if not ids or any(not isinstance(value,int) or isinstance(value,bool) for value in ids):
            raise TypeError('segment ids list must be nonempty and contain only explicit integers')
        ids=torch.tensor(ids,dtype=torch.int64,device=data.device)
    if not isinstance(ids,torch.Tensor):
        raise TypeError('segment ids must be an integer tensor or explicit integer list')
    if ids.dtype not in (torch.int32,torch.int64) or ids.dim()!=1 or data.shape[0]!=ids.numel():
        raise ValueError('segment ids must be same-length integer vector')
    if torch.any(ids<0) or (ids.numel()>1 and torch.any(ids[1:]<ids[:-1])):
        raise ValueError('segment ids must be sorted nonnegative')
    count=int(ids[-1])+1 if ids.numel() else 0
    out=torch.zeros((count,)+tuple(data.shape[1:]),dtype=data.dtype,device=data.device)
    if data.dtype==torch.bfloat16:
        # The locked TF CPU segment kernel rounds after each input-order bf16
        # addition. Torch CPU index_add instead accumulates in float32.
        for row in range(ids.numel()):
            out[ids[row]]=out[ids[row]]+data[row]
    else:
        out=out.index_add(0,ids.to(torch.int64),data)
    if mean:
        counts=torch.zeros(count,dtype=torch.int64,device=data.device).index_add(0,ids.to(torch.int64),torch.ones(ids.numel(),dtype=torch.int64,device=data.device))
        denom=counts.clamp_min(1).reshape((count,)+(1,)*(data.dim()-1))
        if data.dtype==torch.bfloat16:denom=denom.to(data.dtype)
        out=torch.div(out,denom,rounding_mode='trunc').to(data.dtype) if not data.is_floating_point() and not data.is_complex() else out/denom
    return out


def dispatch(source_api, p):
    x=next((p[k] for k in ('x','input','input_','input_tensor','tensor','t','value','operand') if k in p),None)
    if source_api=='tf.linalg.logm':return matrix_log(x)
    if source_api=='tf.linalg.tridiagonal_matmul':return tridiagonal_matmul(pick(p,'diagonals'),pick(p,'rhs'),p.get('diagonals_format','compact'))
    if source_api in ('tf.signal.dct','tf.signal.idct'):
        t=int(p.get('type',2));t=({1:1,2:3,3:2,4:4}[t] if source_api.endswith('idct') else t)
        return dct_tensor(x,t,p.get('n'),p.get('axis',-1),p.get('norm'))
    if source_api=='tf.signal.linear_to_mel_weight_matrix':return mel_matrix(p)
    if source_api=='tf.math.betainc':return regularized_beta(pick(p,'a'),pick(p,'b'),x)
    if source_api=='tf.math.approx_max_k':
        if not p.get('aggregate_to_topk',True):raise ValueError('nonaggregated approximate candidate-set semantics not validated')
        axis=int(p.get('reduction_dimension',-1));k=int(pick(p,'k'))
        if not torch.isfinite(x).all():raise ValueError('approx_max_k shared domain requires finite data')
        if not 0<float(p.get('recall_target',.95))<=1:raise ValueError('invalid recall target')
        if not 0<k<=x.shape[axis]:raise ValueError('invalid top-k extent')
        # Stable descending sort chooses lower source indices on equal values,
        # matching the documented TF top-k tie convention of the CPU fallback.
        ids=torch.argsort(x,dim=axis,descending=True,stable=True).narrow(axis,0,k)
        values=torch.gather(x,axis,ids)
        return values,ids.to(torch.int32)
    if source_api=='tf.clip_by_norm':
        t=p.get('t',x);norm=tf_norm(t,2,p.get('axes'),True);clip=torch.as_tensor(pick(p,'clip_norm'),dtype=t.real.dtype,device=t.device)
        if not t.is_floating_point():raise TypeError('clip_by_norm shared domain requires real floating input')
        if torch.any(clip<0):raise ValueError('shared clip norm must be nonnegative')
        factor=clip/torch.where(norm==0,torch.ones_like(norm),norm)
        return t*torch.minimum(factor,torch.ones_like(factor))
    if source_api=='tf.clip_by_value':
        lo=torch.as_tensor(pick(p,'clip_value_min'),dtype=x.dtype,device=x.device);hi=torch.as_tensor(pick(p,'clip_value_max'),dtype=x.dtype,device=x.device)
        return torch.maximum(torch.minimum(x,hi),lo)
    if source_api=='tf.clip_by_global_norm':
        tensors=pick(p,'t_list');clip=pick(p,'clip_norm');nonempty=[t for t in tensors if t is not None]
        if not nonempty:raise ValueError('global norm requires at least one tensor')
        norm=p.get('use_norm')
        if norm is None:norm=torch.sqrt(sum(torch.sum(t.abs().square()) for t in nonempty))
        norm=torch.as_tensor(norm,dtype=nonempty[0].real.dtype,device=nonempty[0].device)
        factor=torch.minimum(torch.as_tensor(clip,dtype=norm.dtype,device=norm.device)/torch.where(norm==0,torch.ones_like(norm),norm),torch.ones_like(norm))
        return [None if t is None else t*factor for t in tensors],norm
    if source_api=='tf.linalg.normalize':
        order=p.get('ord','euclidean');axes=p.get('axis');n=tf_norm(x,order,axes,True)
        n=n.to(x.dtype)  # TF normalize casts every norm result to tensor.dtype.
        return x/n,n
    if source_api=='tf.math.floordiv':return torch.div(x,pick(p,'y','other'),rounding_mode='floor')
    if source_api=='tf.tensordot':return torch.tensordot(pick(p,'a'),pick(p,'b'),dims=p.get('axes',2))
    if source_api=='tf.stack':
        values=pick(p,'values','x','input')
        if isinstance(values,torch.Tensor):values=values.unbind(0)
        return torch.stack(tuple(values),dim=int(p.get('axis',0)))
    if source_api=='tf.nn.softmax_cross_entropy_with_logits':
        logits=pick(p,'logits');labels=pick(p,'labels').to(logits.dtype);axis=int(p.get('axis',-1))
        return -(labels*torch.nn.functional.log_softmax(logits,dim=axis)).sum(dim=axis)
    if source_api=='tf.nn.sparse_softmax_cross_entropy_with_logits':
        logits=pick(p,'logits');labels=pick(p,'labels').to(torch.int64)
        if tuple(labels.shape)!=tuple(logits.shape[:-1]) or torch.any(labels<0) or torch.any(labels>=logits.shape[-1]):raise ValueError('invalid sparse CE labels')
        return torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1),reduction='none').reshape(labels.shape)
    if source_api in ('tf.linalg.triangular_solve','tf.linalg.solve'):
        a=pick(p,'matrix','a','x');b=pick(p,'rhs','b','y')
        lower=bool(p.get('lower',True))
        if p.get('adjoint',False):a=a.mH;lower=not lower
        return torch.linalg.solve_triangular(a,b,upper=not lower) if source_api.endswith('triangular_solve') else torch.linalg.solve(a,b)
    if source_api=='tf.shape':return torch.tensor(tuple(x.shape),dtype=dtype(p.get('out_type'),torch.int32),device=x.device)
    if source_api=='tf.slice':
        begin,size=ints(pick(p,'begin')),ints(pick(p,'size'))
        if len(begin)!=x.dim() or len(size)!=x.dim():raise ValueError('slice rank mismatch')
        selectors=[]
        for axis,(b,n) in enumerate(zip(begin,size)):
            if b<0 or b>x.shape[axis] or n< -1 or (n>=0 and b+n>x.shape[axis]):raise ValueError('slice out of bounds')
            selectors.append(slice(b,None if n==-1 else b+n))
        return x[tuple(selectors)]
    if source_api in ('tf.math.segment_sum','tf.math.segment_mean'):return segmented(pick(p,'data'),pick(p,'segment_ids'),source_api.endswith('mean'))
    if source_api=='tf.identity':return x.clone()
    if source_api=='tf.broadcast_to':return torch.broadcast_to(x,tuple(ints(pick(p,'shape'))))
    if source_api=='tf.math.sign':return torch.sgn(x) if x.is_complex() else torch.sign(x)
    if source_api=='tf.linalg.cholesky':
        a=pick(p,'input','x');lower=torch.tril(a);a=lower+torch.tril(a,-1).mH
        return torch.linalg.cholesky(a)
    if source_api=='tf.linalg.diag':
        diagonal=pick(p,'diagonal','x','input');k=p.get('k',0)
        if isinstance(k,(list,tuple,torch.Tensor)):
            ks=ints(k)
            if len(ks)!=1:raise ValueError('band-packed matrix_diag is not validated')
            k=ks[0]
        k=int(k);length=diagonal.shape[-1];rows=int(p.get('num_rows',-1));cols=int(p.get('num_cols',-1));fill=p.get('padding_value',0)
        if rows==-1 and cols==-1:
            if not isinstance(fill,torch.Tensor) and fill==0:return torch.diag_embed(diagonal,offset=k)
            rows=cols=length+abs(k)
        elif rows==-1:rows=length+max(-k,0)
        elif cols==-1:cols=length+max(k,0)
        if rows<0 or cols<0 or min(rows-max(-k,0),cols-max(k,0))!=length:raise ValueError('diagonal length differs from output dimensions')
        out=torch.full(tuple(diagonal.shape[:-1])+(rows,cols),fill,dtype=diagonal.dtype,device=diagonal.device)
        out.diagonal(offset=k,dim1=-2,dim2=-1).copy_(diagonal)
        return out
    if source_api in ('tf.math.reduce_max','tf.math.reduce_min','tf.math.reduce_prod'):
        if source_api!='tf.math.reduce_prod' and (x.dtype==torch.bool or x.is_complex()):raise TypeError('TF ordered reductions require real numeric input')
        axes=p.get('axis');axes=tuple(ints(axes)) if isinstance(axes,(list,tuple,torch.Tensor)) else axes;keep=bool(p.get('keepdims',False))
        if source_api.endswith('reduce_prod'):
            if axes is None:
                r=torch.prod(x,dtype=x.dtype);return r.reshape([1]*x.dim()) if keep else r
            if isinstance(axes,tuple):
                r=x
                for axis in sorted((a%x.dim() for a in axes),reverse=True):r=torch.prod(r,dim=axis,keepdim=keep,dtype=x.dtype)
                return r
            return torch.prod(x,dim=axes,keepdim=keep,dtype=x.dtype)
        dims=tuple(range(x.dim())) if axes is None else axes
        if dims==():return x.clone()
        reduced=(dims,) if isinstance(dims,int) else dims
        reduced=tuple(a%x.dim() for a in reduced)
        if len(set(reduced))!=len(reduced):raise ValueError('duplicate reduction axes')
        if any(x.shape[a]==0 for a in reduced):
            shape=tuple((1 if a in reduced else n) for a,n in enumerate(x.shape)) if keep else tuple(n for a,n in enumerate(x.shape) if a not in reduced)
            ismax=source_api.endswith('max')
            if x.dtype==torch.bool:identity=not ismax
            elif x.is_floating_point():identity=-float('inf') if ismax else float('inf')
            elif not x.is_complex():identity=torch.iinfo(x.dtype).min if ismax else torch.iinfo(x.dtype).max
            else:raise TypeError('complex ordered reduction unsupported')
            return torch.full(shape,identity,dtype=x.dtype,device=x.device)
        return (torch.amax if source_api.endswith('max') else torch.amin)(x,dim=dims,keepdim=keep)
    if source_api=='tf.gather':
        params=pick(p,'params');ids=pick(p,'indices');batch=int(p.get('batch_dims',0));axis=int(p.get('axis',batch));axis%=params.dim()
        if batch!=0:raise ValueError('gather adapter currently validates batch_dims=0')
        if torch.any(ids<0) or torch.any(ids>=params.shape[axis]):raise IndexError('gather indices out of bounds')
        r=torch.index_select(params,axis,ids.reshape(-1).to(torch.int64))
        return r.reshape(tuple(params.shape[:axis])+tuple(ids.shape)+tuple(params.shape[axis+1:]))
    if source_api=='tf.math.in_top_k':
        scores=pick(p,'predictions');ids=pick(p,'targets').to(torch.int64);k=int(pick(p,'k'))
        if scores.dim()!=2 or ids.shape!=scores.shape[:1] or k<0:raise ValueError('invalid in_top_k dimensions or k')
        valid=(ids>=0)&(ids<scores.shape[1])
        if k==0 or scores.shape[1]==0:return torch.zeros_like(ids,dtype=torch.bool)
        safe=ids.clamp(0,scores.shape[1]-1);chosen=scores.gather(1,safe[:,None]).squeeze(1)
        if k>=scores.shape[1]:return valid&torch.isfinite(scores).all(1)
        kth=torch.topk(scores,k,dim=-1).values[:,-1]
        return valid&torch.isfinite(scores).all(1)&(chosen>=kth)
    if source_api=='tf.unique':
        if x.dim()!=1 or x.is_complex() or (x.is_floating_point() and torch.isnan(x).any()):raise ValueError('unique requires non-NaN real numeric rank1 input')
        # Torch unique is sorted even sorted=False; recover first-occurrence
        # order and remap inverse indices without host rendering/sorting values.
        values,inverse=torch.unique(x,sorted=True,return_inverse=True)
        first=torch.full((values.numel(),),x.numel(),dtype=torch.int64,device=x.device)
        first.scatter_reduce_(0,inverse,torch.arange(x.numel(),device=x.device),reduce='amin',include_self=True)
        order=torch.argsort(first);remap=torch.empty_like(order);remap[order]=torch.arange(order.numel(),device=x.device)
        return values[order],remap[inverse].to(dtype(p.get('out_idx'),torch.int32))
    raise NotImplementedError('No numeric V2 adapter for '+source_api)


_SPECS={
 'tf.linalg.logm':('torch.linalg.eig','Complex square matrices with a finite, nonzero spectrum and well-conditioned diagonalizable eigenbasis; empty matrices supported.','Principal complex matrix logarithm by V log(D) inv(V); preserves batches. Defective/ill-conditioned cases are rejected.'),
 'tf.linalg.tridiagonal_matmul':('torch.mul','Matching matrix/batch shapes, common float/complex dtype; compact, sequence, matrix representations.','Preserve super/main/sub ordering; ignore final super and first sub entries; full rhs result.'),
 'tf.signal.dct':('torch.matmul','Real float32/float64, rank>=1, axis=-1; I-IV, norm None/ortho except I.','Explicit cosine basis, n truncation/zero-padding; source normalization and public dtype retained.'),
 'tf.signal.idct':('torch.matmul','Same as DCT.','Source inverse-type map1->1,2->3,3->2,4->4; norm=None is intentionally NOT divided by2N.'),
 'tf.signal.linear_to_mel_weight_matrix':('torch.minimum','Positive bin counts/rate, 0<=lower<upper<=Nyquist; float32/float64.','HTK mel triangles linear in mel; 1127*log1p(f/700), DC row explicitly zero; TF defaults retained.'),
 'tf.math.approx_max_k':('torch.argsort','Finite real tensor; aggregate_to_topk=True, valid k/reduction axis/recall. Nonaggregated candidate set unsupported.','Exact stable top-k sort+gather fulfills approximate recall contract; returns values and int32 indices. Does not reproduce approximation performance or algorithm.'),
 'tf.math.betainc':('torch.lgamma','Float32/float64; positive a,b valid domain and invalid negative/out-of-range entries yield NaN; exact zero shape parameters rejected.','Regularized incomplete beta by modified Lentz continued fraction with symmetry, broadcasting and original output dtype.'),
 'tf.clip_by_norm':('torch.linalg.vector_norm','Real floating tensors; nonnegative scalar clip_norm and valid reduction axes.','Clip tensor values, not .grad; retain axes and keep dimensions for broadcasting.'),
 'tf.clip_by_value':('torch.maximum','Compatible numeric input/min/max broadcast shapes.','maximum(minimum(x,max),min); no bound re-sampling.'),
 'tf.clip_by_global_norm':('torch.linalg.vector_norm','Nonempty real/complex tensors of shared compatible type; optional use_norm.','Returns full list and global norm; does not clip gradient attributes.'),
 'tf.linalg.normalize':('torch.linalg.vector_norm','Floating/complex input and supported source norm order/axes.','Returns (normalized,norm), preserving vector/global/matrix norm axes and keepdims.'),
 'tf.math.floordiv':('torch.div','Common supported real dtype, nonzero divisors.','Explicit rounding_mode=floor; integer/float output behavior retained.'),
 'tf.tensordot':('torch.tensordot','Compatible numeric contraction dimensions.','Use exact source a,b and axes; no regeneration/replacement.'),
 'tf.stack':('torch.stack','Nonempty equal-shape numeric values or a rank>=1 source tensor with nonempty first axis (interpreted as the sequence).','Use only original operands and source axis; Tensor-valued source sequences unbind first axis rather than adding another outer dimension.'),
 'tf.nn.softmax_cross_entropy_with_logits':('torch.nn.functional.log_softmax','Compatible floating labels/logits and source axis.','Return each source loss without mean/sum over batch; preserve label/logit roles and full labels, not argmax labels.'),
 'tf.nn.sparse_softmax_cross_entropy_with_logits':('torch.nn.functional.cross_entropy','Floating logits with class dimension last; integer labels matching prefix and valid class ids.','Move class interpretation to last axis via reshape, reduction=none, restore original loss prefix including empty batch.'),
 'tf.linalg.triangular_solve':('torch.linalg.solve_triangular','Square nonsingular triangular input and compatible rhs.','lower/upper and conjugate-adjoint are mapped explicitly; RHS data frozen.'),
 'tf.linalg.solve':('torch.linalg.solve','Square nonsingular input and compatible rhs.','Source adjoint conjugate-transposes only matrix; original rhs retained.'),
 'tf.shape':('torch.tensor','Any supported dense numeric tensor, out_type int32/int64.','Return vector of every actual dimension as requested integer tensor.'),
 'tf.slice':('torch.Tensor.__getitem__','Nonnegative begin, size>=0 or-1, bounds and rank valid.','Multiaxis begin/size; -1 means remaining extent, zero means empty slice.'),
 'tf.math.segment_sum':('torch.Tensor.index_add','Sorted nonnegative integer segment ids matching first data dimension.','Missing segment rows are zero; trailing dimensions and dtype retained.'),
 'tf.math.segment_mean':('torch.Tensor.index_add','Sorted nonnegative integer ids and matching data; common dtype.','Divide sums by actual counts; missing segments zero, integer division truncates.'),
 'tf.identity':('torch.clone','Dense numeric tensor.','Retain data, shape, dtype and value identity via real Torch clone.'),
 'tf.broadcast_to':('torch.broadcast_to','Broadcast-compatible numeric tensor and target shape.','Source shape metadata used as shape, not as replacement tensor data.'),
 'tf.math.sign':('torch.sgn','Real or complex numeric tensor.','Real sign or complex x/abs(x), zeros retained.'),
 'tf.linalg.cholesky':('torch.linalg.cholesky','Lower-triangle-defined positive definite matrix.','Only source lower triangle is authoritative; reconstruct Hermitian matrix before factorization.'),
 'tf.linalg.diag':('torch.diag_embed','Dense numeric diagonal tensors, scalar offset k, optional valid num_rows/cols/padding. Packed bands unsupported.','Last input axis is diagonal length; preserve all batch axes, rectangular output and padding; never treat batch matrix as diagonal extraction.'),
 'tf.math.reduce_max':('torch.amax','Supported ordered dense numeric tensor and valid unique axes.','Exact axis/all-axes/keepdims; values only. Empty reduction uses dtype-specific max identity(-inf/minint/False).'),
 'tf.math.reduce_min':('torch.amin','Supported ordered dense numeric tensor and valid unique axes.','Exact axis/all-axes/keepdims; values only. Empty reduction uses dtype-specific min identity(+inf/maxint/True).'),
 'tf.math.reduce_prod':('torch.prod','Supported dense numeric tensor and valid unique axes.','Source dtype retained, including integer accumulation; keepdims and multi-axis reduction explicit.'),
 'tf.gather':('torch.index_select','Valid integer ids; batch_dims=0.','Preserve scalar/arbitrary index shape and arbitrary source axis; reject invalid ids rather than clamp.'),
 'tf.math.in_top_k':('torch.topk','Rank2 real scores, rank1 integer ids; k>=0.','Inclusive tie threshold, invalid ids and nonfinite rows false; k>=classes and empty batches handled.'),
 'tf.unique':('torch.unique','Non-NaN real numeric rank1 tensor (complex/strings unsupported).','Recover first-occurrence order via scatter amin; inverse indices use source out_idx dtype.'),
}
MAPPING_DETAILS={api:dict(principal=spec[0],conditions=spec[1],parameter_and_output_semantics=spec[2],implementation='mapping.mapping_v2.dispatch',source_parameters=True,no_random_materialization=True) for api,spec in _SPECS.items()}
for _segment_api in ('tf.math.segment_mean','tf.math.segment_sum'):
    MAPPING_DETAILS[_segment_api].update(
        implementation='v3.mapping.mapping_v3.dispatch',
        index_representation='Int32/int64 rank1 Tensor or nonempty explicit Python integer list; bool/float/nested lists rejected; values never rounded or resampled.',
        accumulation_semantics='Locked CPU domain: bfloat16 uses source input-order Torch additions with bfloat16 rounding at every step and source bfloat16 mean denominator conversion; other dtypes retain index_add accumulation.')
SUPPORTED_APIS=frozenset(MAPPING_DETAILS)
UNSUPPORTED_DETAILS={
 'tf.nn.fractional_max_pool':'Torch fractional_max_pool2d uses a different random partition/seed contract and does not return TF row/column pooling sequences. No validated pure-Torch TF random-partition implementation is provided; do not substitute adaptive/max pool.',
 'tf.fingerprint':'No validated Torch-native FarmHash64 byte fingerprint implementation; host hashing plus dummy Torch operation would not test a Torch counterpart.',
 'tf.sparse.cross':'No validated Torch-native heterogeneous string/integer sparse feature-cross representation/semantics.',
}
