from pathlib import Path
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
EXTENSION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXTENSION / "code"))
import craft_mapping_completion as completion
import numpy as np
import tensorflow as tf
import torch


class MappingCompletionTests(unittest.TestCase):
    def assertSame(self, source, target):
        if isinstance(source, (list, tuple)):
            self.assertEqual(len(source), len(target))
            for a,b in zip(source,target): self.assertSame(a,b)
            return
        expected = source.numpy()
        actual = target.detach().cpu().numpy()
        self.assertEqual(expected.shape, actual.shape)
        self.assertEqual(expected.dtype, actual.dtype)
        if np.issubdtype(expected.dtype, np.inexact):
            np.testing.assert_allclose(expected,actual,rtol=1e-6,atol=1e-6,equal_nan=True)
        else:
            np.testing.assert_array_equal(expected,actual)

    def test_bitcast_scalar_equal_narrow_wide_complex_and_empty_bytes(self):
        fixtures = [
            (np.array(-0.0,np.float64),'int64'),
            (np.array(1.25,np.float32),'int8'),
            (np.array(1+2j,np.complex128),'float32'),
            (np.array([[1.,-0.],[np.inf,np.nan]],np.float64),'int8'),
            (np.array([[1.,2.],[3.,4.]],np.float32),'complex64'),
            (np.array([[-1,0,1,2,3,4,5,6]],np.int8),'float64'),
            (np.array([1+2j,-3-4j],np.complex64),'int64'),
            (np.empty((0,2),np.float32),'complex64'),
            (np.empty((0,3),np.float64),'int16'),
        ]
        for array,dtype in fixtures:
            with self.subTest(shape=array.shape,source=str(array.dtype),target=dtype):
                source=tf.bitcast(tf.constant(array),getattr(tf,dtype)).numpy()
                target=completion.bitcast_tensor(torch.from_numpy(array.copy()),getattr(torch,dtype)).numpy()
                self.assertEqual(source.shape,target.shape)
                self.assertEqual(source.dtype,target.dtype)
                self.assertEqual(source.tobytes(),target.tobytes())

    def test_bitcast_noncontiguous_and_bfloat16_shared_bits(self):
        array=np.arange(6,dtype=np.float32).reshape(2,3)
        value=torch.from_numpy(array).T
        expected=tf.bitcast(tf.constant(array.T),tf.int32).numpy()
        actual=completion.bitcast_tensor(value,torch.int32).numpy()
        np.testing.assert_array_equal(expected,actual)
        bf_source=tf.constant([1.,-2.,0.],dtype=tf.bfloat16)
        bf_target=torch.tensor([1.,-2.,0.],dtype=torch.bfloat16)
        expected=tf.bitcast(bf_source,tf.int16).numpy()
        np.testing.assert_array_equal(expected,completion.bitcast_tensor(bf_target,torch.int16).numpy())
        restored=completion.bitcast_tensor(torch.from_numpy(expected),torch.bfloat16)
        self.assertEqual(restored.dtype,torch.bfloat16)
        torch.testing.assert_close(restored,bf_target,rtol=0,atol=0)

    def test_bitcast_rejects_wrong_widening_and_unsupported_bool(self):
        for value,dtype in [(torch.ones(2,4,dtype=torch.int8),torch.float64),
                            (torch.ones((),dtype=torch.int8),torch.int32),
                            (torch.ones(3,dtype=torch.bool),torch.int8)]:
            with self.subTest(shape=value.shape,dtype=dtype):
                with self.assertRaises((ValueError,TypeError)):completion.bitcast_tensor(value,dtype)

    def test_direct_floormod_negative_broadcast(self):
        x=np.array([[-5.,5.]],np.float64);y=np.array([[3.],[-3.]],np.float64)
        self.assertSame(tf.math.floormod(x,y),completion.completed_operation('tf.math.floormod',{'x':torch.from_numpy(x),'y':torch.from_numpy(y)}))

    def test_rank_scalar_and_l2_not_norm(self):
        self.assertSame(tf.rank(tf.constant(3.)),completion.completed_operation('tf.rank',{'x':torch.tensor(3.)}))
        x=np.array([3.,4.],np.float32)
        self.assertSame(tf.nn.l2_loss(x),completion.completed_operation('tf.nn.l2_loss',{'x':torch.from_numpy(x)}))
        self.assertEqual(float(completion.completed_operation('tf.nn.l2_loss',{'x':torch.from_numpy(x)})),12.5)

    def test_bias_axis_and_banded_batch(self):
        x=np.arange(24,dtype=np.float32).reshape(1,2,3,4);bias=np.arange(4,dtype=np.float32)
        for fmt,array in [('NHWC',x),('NCHW',x.transpose(0,3,1,2))]:
            self.assertSame(tf.nn.bias_add(array,bias,data_format=fmt),completion.completed_operation('tf.nn.bias_add',{'x':torch.from_numpy(array.copy()),'bias':torch.from_numpy(bias),'data_format':fmt}))
        matrix=np.arange(24,dtype=np.int32).reshape(2,3,4)
        for lower,upper in [(-1,-1),(0,0),(1,2)]:
            self.assertSame(tf.linalg.band_part(matrix,lower,upper),completion.completed_operation('tf.linalg.band_part',{'x':torch.from_numpy(matrix),'num_lower':lower,'num_upper':upper}))

    def test_gather_nd_trailing_slices_and_partition_order(self):
        x=np.arange(24,dtype=np.int32).reshape(2,3,4);ids=np.array([[1,0],[0,2]],np.int32)
        self.assertSame(tf.gather_nd(x,ids),completion.completed_operation('tf.gather_nd',{'params':torch.from_numpy(x),'indices':torch.from_numpy(ids)}))
        partitions=np.array([[1,0,1],[2,0,2]],np.int32)
        self.assertSame(tf.dynamic_partition(x,partitions,4),completion.completed_operation('tf.dynamic_partition',{'data':torch.from_numpy(x),'partitions':torch.from_numpy(partitions),'num_partitions':4}))

    def test_stitch_duplicate_overwrite_and_scatter_duplicate_sum(self):
        ids=[np.array([0,1],np.int32),np.array([1,2],np.int32)]
        data=[np.array([[1,2],[3,4]],np.int32),np.array([[8,9],[5,6]],np.int32)]
        self.assertSame(tf.dynamic_stitch(ids,data),completion.completed_operation('tf.dynamic_stitch',{'indices':[torch.from_numpy(v) for v in ids],'data':[torch.from_numpy(v) for v in data]}))
        indices=np.array([[0],[0],[2]],np.int32);updates=np.array([[1.,2.],[3.,4.],[5.,6.]],np.float32)
        self.assertSame(tf.scatter_nd(indices,updates,[3,2]),completion.completed_operation('tf.scatter_nd',{'indices':torch.from_numpy(indices),'updates':torch.from_numpy(updates),'shape':[3,2]}))

    def test_reverse_sequence_nonstandard_axes_and_zero_length(self):
        x=np.arange(4*2*3,dtype=np.float32).reshape(4,2,3)
        self.assertSame(tf.reverse_sequence(x,[3,0,4],seq_axis=0,batch_axis=2),completion.completed_operation('tf.reverse_sequence',{'x':torch.from_numpy(x),'seq_lengths':[3,0,4],'seq_axis':0,'batch_axis':2}))

    def test_confusion_weight_dtype_and_topk_ties(self):
        labels=np.array([0,1,1],np.int32);pred=np.array([1,1,1],np.int32);weights=np.array([0.5,1.,2.],np.float64)
        self.assertSame(tf.math.confusion_matrix(labels,pred,num_classes=3,weights=weights,dtype=tf.float64),completion.completed_operation('tf.math.confusion_matrix',{'labels':torch.from_numpy(labels),'predictions':torch.from_numpy(pred),'weights':torch.from_numpy(weights),'dtype':'float64','num_classes':3}))
        scores=np.array([[3.,2.,2.],[1.,1.,1.],[0.,np.nan,1.]],np.float32);targets=np.array([2,2,0],np.int32)
        self.assertSame(tf.math.in_top_k(targets,scores,2),completion.completed_operation('tf.math.in_top_k',{'targets':torch.from_numpy(targets),'predictions':torch.from_numpy(scores),'k':2}))

    def test_space_batch_unequal_blocks_padding_and_crop_inverse(self):
        x=np.arange(1*3*4*2,dtype=np.int32).reshape(1,3,4,2);blocks=[2,3];pads=[[0,1],[1,1]]
        expected=tf.space_to_batch(x,blocks,pads)
        actual=completion.completed_operation('tf.space_to_batch',{'input':torch.from_numpy(x),'block_shape':blocks,'paddings':pads})
        self.assertSame(expected,actual)
        self.assertSame(tf.batch_to_space(expected,blocks,pads),completion.completed_operation('tf.batch_to_space',{'x':actual,'block_shape':blocks,'crops':pads}))

    def test_frozen_mapping_and_source_only_case_enrichment(self):
        report=completion.build_audit_report()
        self.assertEqual(report['source_api_count'],210)
        self.assertEqual(report['effective_omission_count'],67)
        self.assertEqual(len({r['source_api'] for r in report['entries']}),210)
        source=[{'case_id':'x','tf_api':'tf.bitcast'},{'case_id':'y','tf_api':'tf.math.abs'},{'case_id':'z','tf_api':'tf.strings.join'}]
        copied=completion.enriched_cases(source)
        self.assertEqual(copied[0]['pytorch_api'],'torch.Tensor.view')
        self.assertEqual(copied[1]['pytorch_api'],'torch.abs')
        self.assertIsNone(copied[2]['pytorch_api'])
        self.assertNotIn('pytorch_api',source[0])

    def test_native_bitcast_execution_export_and_private_adapter(self):
        comparator=completion.comparator_factory(12)
        x=np.array([[1.,-2.],[3.,4.]],np.float64)
        source={'api':'tf.bitcast','_tf_api':'tf.bitcast','x':x,'type':'int8'}
        target=dict(source,api='torch.Tensor.view')
        comparator._fixed_source_case=source
        result=comparator._execute_test_case_sequential('tf.bitcast','torch.Tensor.view',source,target)
        self.assertTrue(result['tf_success'],result)
        self.assertTrue(result['pytorch_success'],result)
        self.assertTrue(result['results_match'],result)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'target.py'
            completion.export_script(comparator,target,'torch.Tensor.view','torch',path)
            namespace={};exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),namespace)
            self.assertSame(tf.bitcast(x,tf.int8),namespace['result'])
            namespace['_arrays'].close()
        import craft_adapter
        original=craft_adapter.bare_comparator
        private=completion.create_adapter(object(),output_root=Path(tempfile.gettempdir())/'unused_mapping_completion')
        self.assertIs(craft_adapter.bare_comparator,original)
        self.assertIs(private.run.__globals__['bare_comparator'],completion.comparator_factory)

    def test_actual_frozen_bitcast_full_scheduler_fake_skip_no_network(self):
        path=completion.EXPERIMENT/'data/cases/tfpt-adf2c1f56ad97901/case.json'
        case=completion.enriched_cases([json.loads(path.read_text(encoding='utf-8'))])[0]
        calls=[]
        def create(**request):
            calls.append(request)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"operation":"skip"}'))],usage=None,model='offline-fake')
        client=types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        docs=json.loads((completion.EXPERIMENT/'data/crossprobe_public_docs_v2.json').read_text(encoding='utf-8'))['apis']
        lookup={name:value['doc'] for name,value in docs.items()}
        with tempfile.TemporaryDirectory() as directory:
            adapter=completion.create_adapter(client,output_root=directory,documents=lookup)
            result=adapter.run(case)
            self.assertTrue(result['executable'],result)
            self.assertEqual(len(result['attempts']),1)
            self.assertEqual(result['attempts'][0]['execution_result']['status'],'consistent')
            self.assertTrue(Path(result['target_code_path']).is_file())
            self.assertEqual(len(calls),1)
            self.assertIn('DIFFERENCE-GUIDED FUZZING',calls[0]['messages'][1]['content'])


if __name__ == '__main__':unittest.main()
