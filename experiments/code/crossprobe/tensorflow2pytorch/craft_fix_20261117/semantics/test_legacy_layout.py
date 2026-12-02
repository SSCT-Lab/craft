"""Small differential contract tests, not a re-run of the frozen F1 targets."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import unittest
import numpy as np
import torch
import tensorflow as tf
from legacy_layout import dispatch, MAPPING_DETAILS, SUPPORTED_APIS
torch.set_num_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


class LayoutContracts(unittest.TestCase):
    def setUp(self):self.rng=np.random.default_rng(20261117)
    def random(self,shape,dtype=np.float32):return self.rng.normal(size=shape).astype(dtype)
    def check(self,actual,expected,tol=3e-5):
        a=actual.detach().cpu().numpy();b=expected.numpy() if hasattr(expected,'numpy') else np.asarray(expected)
        self.assertEqual(a.shape,b.shape)
        self.assertEqual(a.dtype,b.dtype)
        if a.dtype.kind in 'iub':np.testing.assert_array_equal(a,b)
        else:np.testing.assert_allclose(a,b,rtol=tol,atol=tol,equal_nan=True)

    def test_conv1d_channels_stride_same(self):
        x=self.random((2,7,3));w=self.random((4,3,5))
        p={'x':x,'filters':w,'stride':2,'padding':'SAME'}
        self.check(dispatch('tf.nn.conv1d',p),tf.nn.conv1d(x,w,stride=2,padding='SAME'))

    def test_conv2d_nonsymmetric_same_stride(self):
        x=self.random((2,7,8,2));w=self.random((4,3,2,3))
        p={'input':x,'filters':w,'strides':[1,2,3,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.conv2d',p),tf.nn.conv2d(x,w,strides=p['strides'],padding='SAME'))

    def test_conv3d_filter_layout_double(self):
        x=self.random((1,4,5,6,2),np.float64);w=self.random((2,3,2,2,3),np.float64)
        p={'input':x,'filters':w,'strides':[1,2,1,2,1],'padding':'VALID'}
        self.check(dispatch('tf.nn.conv3d',p),tf.nn.conv3d(x,w,strides=p['strides'],padding='VALID'),1e-10)

    def test_forward_grouped_conv2d_contract(self):
        x=self.random((2,5,6,4));w=self.random((3,2,2,6))
        p={'input':x,'filters':w,'strides':[1,1,2,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.conv2d',p),tf.nn.conv2d(x,w,strides=p['strides'],padding='SAME'))

    def test_grouped_conv3d_is_outside_shared_contract(self):
        x=self.random((2,4,5,6,4));w=self.random((2,3,2,2,6))
        p={'input':x,'filters':w,'strides':[1,1,2,1,1],'padding':'VALID'}
        with self.assertRaises(tf.errors.InvalidArgumentError):
            tf.nn.conv3d(x,w,strides=p['strides'],padding='VALID')
        with self.assertRaises(ValueError):dispatch('tf.nn.conv3d',p)

    def test_ncdhw_channel_valid_conv3d_zero_window_domain(self):
        x=self.random((1,1,2,3,1));w=self.random((3,1,1,1,3))
        p={'input':x,'filters':w,'strides':[1,1,1,1,1],'padding':'VALID','data_format':'NCDHW'}
        self.check(dispatch('tf.nn.conv3d',p),tf.nn.conv3d(x,w,strides=p['strides'],padding='VALID',data_format='NCDHW'))

    def test_atrous_asymmetric_effective_kernel(self):
        x=self.random((2,6,7,2));w=self.random((2,2,2,3))
        p={'x':x,'filters':w,'rate':3,'padding':'SAME'}
        self.check(dispatch('tf.nn.atrous_conv2d',p),tf.nn.atrous_conv2d(x,w,rate=3,padding='SAME'))

    def test_depthwise_channels_multiplier_strided_same(self):
        x=self.random((2,5,6,2));w=self.random((2,3,2,3))
        p={'input':x,'filter':w,'strides':[1,2,2,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.depthwise_conv2d',p),tf.nn.depthwise_conv2d(x,w,strides=p['strides'],padding='SAME'))

    def test_transpose1d_same_stride2_origin(self):
        x=self.random((2,4,3));w=self.random((3,2,3))
        p={'x':x,'filters':w,'output_shape':[2,8,2],'strides':[1,2,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.conv1d_transpose',p),tf.nn.conv1d_transpose(x,w,output_shape=p['output_shape'],strides=p['strides'],padding='SAME'))

    def test_transpose1d_valid_kernel_less_than_stride(self):
        x=self.random((1,4,2));w=self.random((1,3,2))
        p={'x':x,'filters':w,'output_shape':[1,12,3],'strides':3,'padding':'VALID'}
        self.check(dispatch('tf.nn.conv1d_transpose',p),tf.nn.conv1d_transpose(x,w,output_shape=p['output_shape'],strides=3,padding='VALID'))

    def test_transpose2d_asymmetric_origin_and_multichannel(self):
        x=self.random((2,3,4,2));w=self.random((3,2,3,2))
        p={'x':x,'filters':w,'output_shape':[2,6,8,3],'strides':[1,2,2,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.conv2d_transpose',p),tf.nn.conv2d_transpose(x,w,output_shape=p['output_shape'],strides=p['strides'],padding='SAME'))

    def test_transpose3d_asymmetric_origin(self):
        x=self.random((2,2,3,4,2));w=self.random((2,3,2,3,2))
        p={'x':x,'filters':w,'output_shape':[2,4,6,8,3],'strides':[1,2,2,2,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.conv3d_transpose',p),tf.nn.conv3d_transpose(x,w,output_shape=p['output_shape'],strides=p['strides'],padding='SAME'))

    def test_transpose3d_empty_batch_keeps_explicit_shape(self):
        x=self.random((0,3,4,3,2));w=self.random((3,3,3,2,2))
        p={'x':x,'filters':w,'output_shape':[0,6,8,6,2],'strides':[1,2,2,2,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.conv3d_transpose',p),tf.nn.conv3d_transpose(x,w,output_shape=p['output_shape'],strides=p['strides'],padding='SAME'))

    def test_avg_pool_same_excludes_padding(self):
        x=self.random((2,4,5,3));p={'input':x,'ksize':[1,3,2,1],'strides':[1,2,2,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.avg_pool',p),tf.nn.avg_pool(x,ksize=p['ksize'],strides=p['strides'],padding='SAME'))
        ones=np.ones_like(x);p['input']=ones
        self.check(dispatch('tf.nn.avg_pool',p),np.ones((2,2,3,3),np.float32))

    def test_avg_pool3d_same_partial_windows(self):
        x=self.random((1,3,4,5,2));p={'input':x,'ksize':[1,2,3,2,1],'strides':[1,2,2,3,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.avg_pool3d',p),tf.nn.avg_pool3d(x,ksize=p['ksize'],strides=p['strides'],padding='SAME'))

    def test_max_pool_negative_data_padding(self):
        x=-np.arange(1,1+2*5*6*3,dtype=np.float32).reshape(2,5,6,3)
        p={'input':x,'ksize':[1,2,4,1],'strides':[1,3,2,1],'padding':'SAME'}
        self.check(dispatch('tf.nn.max_pool',p),tf.nn.max_pool(x,ksize=p['ksize'],strides=p['strides'],padding='SAME'))

    def test_depth_to_space_dcr_multichannel(self):
        x=np.arange(1*2*3*12,dtype=np.float32).reshape(1,2,3,12)
        self.check(dispatch('tf.nn.depth_to_space',{'x':x,'block_size':2}),tf.nn.depth_to_space(x,2))

    def test_space_to_depth_dcr_multichannel(self):
        x=np.arange(2*4*6*3,dtype=np.float32).reshape(2,4,6,3)
        self.check(dispatch('tf.nn.space_to_depth',{'x':x,'block_size':2}),tf.nn.space_to_depth(x,2))

    def test_depth_to_space_empty_batch(self):
        x=np.empty((0,2,3,12),np.float32)
        self.check(dispatch('tf.nn.depth_to_space',{'x':x,'block_size':2}),tf.nn.depth_to_space(x,2))

    def test_nchw_dcr_layout_is_explicit(self):
        x=np.arange(2*12*2*3,dtype=np.float32).reshape(2,12,2,3)
        expected=tf.transpose(tf.nn.depth_to_space(tf.transpose(x,(0,2,3,1)),2),(0,3,1,2))
        self.check(dispatch('tf.nn.depth_to_space',{'x':x,'block_size':2,'data_format':'NCHW'}),expected)

    def test_roll_negative_and_repeated_axes(self):
        x=np.arange(24,dtype=np.int32).reshape(2,3,4)
        self.check(dispatch('tf.roll',{'x':x,'shift':[1,-2,5],'axis':[-1,0,-1]}),tf.roll(x,shift=[1,-2,5],axis=[-1,0,-1]))

    def test_mapping_contract_inventory(self):
        self.assertEqual(SUPPORTED_APIS,set(MAPPING_DETAILS))
        for api,info in MAPPING_DETAILS.items():
            self.assertTrue(info['principal'].startswith('torch.'))
            self.assertTrue(info['conditions'],api)

    def test_reflect_all_three_axes_int64_exact(self):
        x=np.arange(24,dtype=np.int64).reshape(2,3,4)+2**60
        pads=[[1,1],[1,2],[2,3]]
        self.check(dispatch('tf.pad',{'tensor':x,'paddings':pads,'mode':'REFLECT'}),tf.pad(x,pads,mode='REFLECT'))

    def test_symmetric_edges_and_equal_dimension_pad(self):
        x=np.arange(24,dtype=np.int32).reshape(2,3,4)
        pads=[[1,2],[0,3],[2,1]]
        self.check(dispatch('tf.pad',{'tensor':x,'paddings':pads,'mode':'SYMMETRIC'}),tf.pad(x,pads,mode='SYMMETRIC'))

    def test_constant_int64_fill_not_rounded_to_float(self):
        x=np.arange(6,dtype=np.int64).reshape(2,3)+2**60;pads=[[1,0],[2,1]]
        value=2**60+1
        self.check(dispatch('tf.pad',{'tensor':x,'paddings':pads,'constant_values':value}),tf.pad(x,pads,constant_values=value))

    def test_frame_axis0_pad_end(self):
        x=np.arange(14,dtype=np.int32).reshape(7,2)
        p={'signal':x,'frame_length':4,'frame_step':3,'axis':0,'pad_end':True,'pad_value':99}
        self.check(dispatch('tf.signal.frame',p),tf.signal.frame(x,4,3,pad_end=True,pad_value=99,axis=0))

    def test_frame_rank5_last_axis(self):
        x=np.arange(2*1*3*1*6,dtype=np.int32).reshape(2,1,3,1,6)
        p={'signal':x,'frame_length':3,'frame_step':2,'pad_end':True,'pad_value':99}
        self.check(dispatch('tf.signal.frame',p),tf.signal.frame(x,3,2,pad_end=True,pad_value=99))

    def test_frame_empty_and_short_nonpadded(self):
        for shape,pad_end in [((0,),True),((2,1,3),False)]:
            x=np.zeros(shape,np.float32);p={'signal':x,'frame_length':4,'frame_step':2,'pad_end':pad_end}
            self.check(dispatch('tf.signal.frame',p),tf.signal.frame(x,4,2,pad_end=pad_end))

    def test_leaky_integer_public_conversion(self):
        x=np.array([[-9,-1,0,2,8]],np.int32)
        self.check(dispatch('tf.nn.leaky_relu',{'x':x,'alpha':0.2}),tf.nn.leaky_relu(x,alpha=0.2))

    def test_leaky_nondefault_float_alpha(self):
        x=self.random((2,5),np.float64)
        # TF stores the alpha op attribute as float32 even for float64 input;
        # Torch accepts a double scalar. The observed ~1.49e-8 relative delta
        # is arithmetic precision, not a layout/parameter semantic mismatch.
        self.check(dispatch('tf.nn.leaky_relu',{'x':x,'alpha':0.1}),tf.nn.leaky_relu(x,alpha=0.1),1e-7)


if __name__=='__main__':unittest.main(verbosity=2)
