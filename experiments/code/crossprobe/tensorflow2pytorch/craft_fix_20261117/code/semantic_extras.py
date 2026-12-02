"""Explicit narrow shared-domain fixes not covered by generic API renaming."""
import torch
SUPPORTED_APIS=frozenset({'tf.quantization.quantize'})
MAPPING_DETAILS={'tf.quantization.quantize':{
 'principal':'torch.quantize_per_tensor','conditions':['float32 finite tensor','MIN_COMBINED, quint8, scalar min_range=0,max_range=1',
   'default axis=-1, narrow_range=False, HALF_AWAY_FROM_ZERO, ensure_minimum_range=0.01',
   'exclude float32 half-step rounding neighborhoods (64 epsilon scaled margin); other modes/ranges/rounding contracts remain unsupported'],
 'parameter_and_output_semantics':'Native step is (max-min)/255, not its inverse. Return uint8 quantized storage plus float32 min/max; all three source outputs retained.',
 'implementation':'semantic_extras.dispatch','source_parameters':True,'no_random_materialization':True}}
def dispatch(source_api,p):
 if source_api!='tf.quantization.quantize':raise ValueError(source_api)
 x=p.get('input',p.get('x'));mode=p.get('mode','MIN_COMBINED')
 token=str(p.get('T','quint8')).replace("<dtype: '",'').replace("'>",'').split('.')[-1]
 if x.dtype!=torch.float32 or not bool(torch.isfinite(x).all()) or mode!='MIN_COMBINED' or token!='quint8':
  raise ValueError('Unsupported quantize dtype, finite-input or mode domain')
 if float(p.get('min_range',0))!=0 or float(p.get('max_range',1))!=1:
  raise ValueError('Quantize shared-domain adapter currently validates scalar range0..1')
 if (p.get('axis',-1)!=-1 or p.get('narrow_range',False)!=False or
     p.get('round_mode','HALF_AWAY_FROM_ZERO')!='HALF_AWAY_FROM_ZERO' or
     float(p.get('ensure_minimum_range',0.01))!=0.01):
  raise ValueError('Quantize shared domain requires default axis, range and rounding options')
 scaled=x.clamp(0,1)*255
 margin=64*torch.finfo(torch.float32).eps*torch.maximum(scaled.abs(),torch.ones_like(scaled))
 if bool(((scaled-torch.floor(scaled)-0.5).abs()<=margin).any()):
  raise ValueError('Quantize half-step numerical neighborhood requires separate contract')
 q=torch.quantize_per_tensor(x,scale=1.0/255,zero_point=0,dtype=torch.quint8)
 return q.int_repr(),torch.tensor(0.,dtype=torch.float32),torch.tensor(1.,dtype=torch.float32)
