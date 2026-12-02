"""Offline implementation QA against the installed TensorFlow 2.20 contracts.

Not migration results: no LLM, no source resampling, no final-run edits.
"""
import ast,contextlib,inspect,io,json,math,os,sys,unittest
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import tensorflow as tf
import torch
from mapping_v2 import dispatch,dct_tensor,regularized_beta
torch.set_num_threads(1);tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1)
HERE=Path(__file__).resolve().parent
FULL=HERE.parents[1]/'full3_20261117'


def as_torch(x):
    if isinstance(x,tf.Tensor):
        if x.dtype==tf.bfloat16:return torch.tensor(tf.cast(x,tf.float32).numpy(),dtype=torch.bfloat16)
        if x.dtype==tf.string:raise TypeError('string tensor has no numeric adapter')
        return torch.from_numpy(np.array(x.numpy(),copy=True))
    if isinstance(x,dict):return {k:as_torch(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return type(x)(as_torch(v) for v in x)
    if isinstance(x,tf.dtypes.DType):return str(x.name)
    return x


def array(x):
    if isinstance(x,tf.Tensor):return tf.cast(x,tf.float32).numpy() if x.dtype==tf.bfloat16 else x.numpy()
    if isinstance(x,torch.Tensor):return x.detach().to(torch.float32).numpy() if x.dtype==torch.bfloat16 else x.detach().numpy()
    return np.asarray(x)


def compare(a,b,rtol=1e-5,atol=1e-6):
    if isinstance(a,(list,tuple)):
        assert isinstance(b,(tuple,list)) and len(a)==len(b)
        for x,y in zip(a,b):compare(x,y,rtol,atol)
        return
    if a is None:assert b is None;return
    aa,bb=array(a),array(b)
    assert aa.shape==bb.shape,(aa.shape,bb.shape)
    assert aa.dtype==bb.dtype,(aa.dtype,bb.dtype)
    np.testing.assert_allclose(aa,bb,rtol=rtol,atol=atol,equal_nan=True)


class MappingQA(unittest.TestCase):
    def eq(self,api,p,fn,rtol=1e-5,atol=1e-6):
        before={k:array(v).copy() for k,v in p.items() if isinstance(v,tf.Tensor)}
        wanted=fn(**p);actual=dispatch(api,as_torch(p));compare(wanted,actual,rtol,atol)
        for k,v in before.items():np.testing.assert_array_equal(array(p[k]),v)

    def test_dct_all_types_normalizations_lengths(self):
        data=tf.constant(np.arange(24,dtype=np.float64).reshape(2,3,4)/7-.9)
        for t in [1,2,3,4]:
            for norm in ([None] if t==1 else [None,'ortho']):
                for n in [None,3,7]:
                    with self.subTest(t=t,norm=norm,n=n):
                        p=dict(input=data,type=t,n=n,norm=norm)
                        self.eq('tf.signal.dct',p,tf.signal.dct,atol=1e-12)
                        self.eq('tf.signal.idct',p,tf.signal.idct,atol=1e-12)

    def test_dct_rejects_bad_domain(self):
        with self.assertRaises(ValueError):dct_tensor(torch.ones(1),1)
        with self.assertRaises(ValueError):dct_tensor(torch.ones(3),2,axis=0)

    def test_tridiagonal_formats_batch_complex(self):
        rng=np.random.default_rng(121)
        for complex_input in [False,True]:
            d=rng.normal(size=(2,3,4));r=rng.normal(size=(2,4,2))
            if complex_input:d=d+1j*rng.normal(size=d.shape);r=r+1j*rng.normal(size=r.shape)
            d=tf.constant(d);r=tf.constant(r)
            self.eq('tf.linalg.tridiagonal_matmul',dict(diagonals=d,rhs=r),tf.linalg.tridiagonal_matmul,atol=1e-12)
            self.eq('tf.linalg.tridiagonal_matmul',dict(diagonals=[d[:,i,:] for i in range(3)],rhs=r,diagonals_format='sequence'),tf.linalg.tridiagonal_matmul,atol=1e-12)
            dense=tf.constant(rng.normal(size=(2,4,4)).astype(d.dtype.as_numpy_dtype))
            self.eq('tf.linalg.tridiagonal_matmul',dict(diagonals=dense,rhs=r,diagonals_format='matrix'),tf.linalg.tridiagonal_matmul,atol=1e-12)

    def test_logm_nonnormal_and_empty(self):
        for a in [np.array([[2+.2j,1-.1j],[.4j,1+.6j]],np.complex128),np.empty((0,2,2),np.complex64),np.empty((2,0,0),np.complex64)]:
            self.eq('tf.linalg.logm',dict(input=tf.constant(a)),tf.linalg.logm,atol=1e-10)

    def test_mel_dc_dtype_and_shape(self):
        for dt in [tf.float32,tf.float64]:
            self.eq('tf.signal.linear_to_mel_weight_matrix',dict(dtype=dt),tf.signal.linear_to_mel_weight_matrix,rtol=3e-5,atol=2e-6)
            self.eq('tf.signal.linear_to_mel_weight_matrix',dict(dtype=dt,num_mel_bins=80,num_spectrogram_bins=1025,sample_rate=24000.,lower_edge_hertz=80.,upper_edge_hertz=12000.),tf.signal.linear_to_mel_weight_matrix,rtol=4e-5,atol=8e-6)

    def test_betainc_valid_boundaries_nan_broadcast(self):
        for dt in [tf.float32,tf.float64]:
            a=tf.constant([.1,1.,2.,10.,50.,.5,-1.,2.],dtype=dt)
            b=tf.constant([.2,2.,1.,30.,.5,3.,1.,1.],dtype=dt)
            x=tf.constant([.1,.0,1.,.3,.99,.5,.3,1.1],dtype=dt)
            self.eq('tf.math.betainc',dict(a=a,b=b,x=x),tf.math.betainc,rtol=1e-5 if dt==tf.float32 else 2e-12,atol=1e-7 if dt==tf.float32 else 1e-13)
            self.eq('tf.math.betainc',dict(a=.1,b=tf.ones((2,3),dt),x=tf.constant(.1,dt)),tf.math.betainc,rtol=1e-5)

    def test_clipping_and_norm_parameter_semantics(self):
        x=tf.constant([[0.,0.,0.],[3.,4.,12.]],tf.float64)
        for axes in [None,[0],[1],[0,1]]:
            self.eq('tf.clip_by_norm',dict(t=x,clip_norm=4.,axes=axes),tf.clip_by_norm,atol=1e-12)
        for axis in [None,0,1,[0,1]]:
            for order in ['euclidean',1,2,np.inf]:
                self.eq('tf.linalg.normalize',dict(tensor=x,ord=order,axis=axis),tf.linalg.normalize,atol=1e-12)
        z=tf.complex(x,tf.ones_like(x))
        for axis in [None,1,[0,1]]:
            for order in ['euclidean',1,2,np.inf]:
                self.eq('tf.linalg.normalize',dict(tensor=z,ord=order,axis=axis),tf.linalg.normalize,atol=1e-12)
        self.eq('tf.clip_by_global_norm',dict(t_list=[x,x[:1]],clip_norm=2.),tf.clip_by_global_norm,atol=1e-12)
        self.eq('tf.clip_by_value',dict(t=x,clip_value_min=1.,clip_value_max=4.),tf.clip_by_value,atol=1e-12)
        self.eq('tf.math.floordiv',dict(x=tf.constant([-3,-1,3],tf.int32),y=tf.constant([2,2,-2],tf.int32)),tf.math.floordiv)

    def test_slice_shape_preserve_empty_boundary(self):
        x=tf.reshape(tf.range(24),[2,3,4])
        for begin,size in [([0,1,0],[2,-1,2]),([2,0,0],[0,3,4]),([0,0,0],[-1,-1,-1])]:
            self.eq('tf.slice',dict(input_=x,begin=begin,size=size),lambda input_,**kw:tf.slice(input_,**kw))
        for out in [tf.int32,tf.int64]:self.eq('tf.shape',dict(input=x,out_type=out),tf.shape)

    def test_segment_holes_integer_and_empty(self):
        for dt in [tf.float64,tf.int32]:
            data=tf.constant([[1,-2],[2,-5],[3,4]],dtype=dt);ids=tf.constant([0,0,2])
            for api,fn in [('tf.math.segment_sum',tf.math.segment_sum),('tf.math.segment_mean',tf.math.segment_mean)]:self.eq(api,dict(data=data,segment_ids=ids),fn)

    def test_gather_and_unique_first_occurrence(self):
        self.eq('tf.gather',dict(params=tf.reshape(tf.range(24),[2,3,4]),indices=tf.constant([[2,0],[1,1]]),axis=1),tf.gather)
        for out in [tf.int32,tf.int64]:self.eq('tf.unique',dict(x=tf.constant([5,3,5,1,3]),out_idx=out),tf.unique)

    def test_solve_cholesky_tensordot(self):
        a=tf.constant([[2.,0.],[3.,4.]],tf.float64);b=tf.constant([[1.,2.],[3.,5.]],tf.float64)
        for adj in [False,True]:self.eq('tf.linalg.triangular_solve',dict(matrix=a,rhs=b,lower=True,adjoint=adj),tf.linalg.triangular_solve,atol=1e-12)
        self.eq('tf.linalg.cholesky',dict(input=tf.constant([[4.,100.],[1.,3.]],tf.float64)),tf.linalg.cholesky,atol=1e-12)
        self.eq('tf.tensordot',dict(a=a,b=b,axes=([1],[0])),tf.tensordot,atol=1e-12)

    def test_diag_batches_offsets_and_empty_reductions(self):
        for shape in [(4,),(2,3),(2,3,4)]:
            x=tf.reshape(tf.range(np.prod(shape)),shape)
            for offset in [-2,0,1]:self.eq('tf.linalg.diag',dict(diagonal=x,k=offset),tf.linalg.diag)
        self.eq('tf.linalg.diag',dict(diagonal=tf.constant([1,2]),k=-1,num_rows=3,num_cols=4,padding_value=9),tf.linalg.diag)
        for dt in [tf.float32,tf.int32]:
            for shape,axis in [((0,3),None),((2,0),1),((0,3),1),((2,0,4),[0,1])]:
                for keep in [False,True]:
                    for api,fn in [('tf.math.reduce_max',tf.reduce_max),('tf.math.reduce_min',tf.reduce_min)]:
                        self.eq(api,dict(input_tensor=tf.zeros(shape,dtype=dt),axis=axis,keepdims=keep),fn)

    def test_in_top_k_invalid_ids_ties_and_empty(self):
        scores=tf.constant([[1.,2.,2.],[3.,1.,2.]])
        for k in [0,1,3,5]:self.eq('tf.math.in_top_k',dict(predictions=scores,targets=tf.constant([1,5]),k=k),tf.math.in_top_k)

    def test_stack_and_cross_entropy_unreduced_last_axis(self):
        data=tf.reshape(tf.range(24,dtype=tf.float32),[2,3,4])
        for axis in [0,1,-1]:
            self.eq('tf.stack',dict(values=data,axis=axis),tf.stack)
            self.eq('tf.stack',dict(values=[data,data+1],axis=axis),tf.stack)
        for shape in [(4,),(2,4),(2,1,4)]:
            logits=tf.reshape(tf.range(np.prod(shape),dtype=tf.float32),shape)/10
            labels=tf.ones(shape,tf.float32)/shape[-1]
            self.eq('tf.nn.softmax_cross_entropy_with_logits',dict(labels=labels,logits=logits),tf.nn.softmax_cross_entropy_with_logits)
        for shape in [(2,1,4),(0,4),(1,3)]:
            self.eq('tf.nn.sparse_softmax_cross_entropy_with_logits',dict(labels=tf.zeros(shape[:-1],tf.int32),logits=tf.zeros(shape,tf.float32)),tf.nn.sparse_softmax_cross_entropy_with_logits)

    def test_32_frozen_numeric_omissions_offline(self):
        apis={'tf.linalg.logm','tf.linalg.tridiagonal_matmul','tf.math.approx_max_k','tf.math.betainc','tf.signal.dct','tf.signal.idct','tf.signal.linear_to_mel_weight_matrix'}
        campaign=json.loads((FULL/'results/f1/campaign.json').read_text(encoding='utf-8'))
        receipts=[]
        for c in campaign['cases']:
            if c['tf_api'] not in apis:continue
            if c['tf_api']=='tf.math.approx_max_k' and not c['original_case']['inputs'].get('aggregate_to_topk',True):continue
            with self.subTest(case_id=c['case_id'],api=c['tf_api']):
                namespace={}
                with contextlib.redirect_stdout(io.StringIO()):exec(compile(Path(c['source_code_path']).read_text(encoding='utf-8'),c['source_code_path'],'exec'),namespace)
                tree=ast.parse(Path(c['source_code_path']).read_text(encoding='utf-8'))
                call=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='result' for t in n.targets))
                args=[eval(compile(ast.Expression(v),'source_arg','eval'),namespace) for v in call.args]
                kwargs={v.arg:eval(compile(ast.Expression(v.value),'source_arg','eval'),namespace) for v in call.keywords}
                fn=eval(c['tf_api'],{'tf':tf});p=inspect.signature(fn).bind(*args,**kwargs).arguments
                actual=dispatch(c['tf_api'],as_torch(p));compare(namespace['result'],actual,rtol=1e-4,atol=1e-5)
                receipts.append({'case_id':c['case_id'],'source_api':c['tf_api'],'comparison_passed':True})
        self.assertEqual(len(receipts),32)
        (HERE/'numeric_frozen_qa.json').write_text(json.dumps({'scope':'Offline implementation QA only; not migration result or API generation','model_requests':0,'case_count':len(receipts),'comparisons':receipts},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':unittest.main(verbosity=2)
