"""Versioned source-semantic bridges with strict frozen operand binding.

The original scheduler, repair/fuzz budgets and source materializations remain
read-only dependencies. A repaired mapping declares a tested shared domain and
an explicit Torch composition; missing roles never create replacement inputs.
"""
import ast,copy,inspect,json,math,sys
from pathlib import Path
from fix_common import ROOT,EXP,EXT,load_module,atomic,sha,native
import craft_mapping_completion as previous
import mapping_v2 as numeric
import legacy_layout as layout
import semantic_extras as extras
from frozen_binding import bind_target_operands,BindingError
from integration_audit import audit_semantic_prepare,audit_semantic_export,audit_native_prepare

SEMANTIC_APIS=set(previous.ADDITIONS)|set(numeric.SUPPORTED_APIS)|set(layout.SUPPORTED_APIS)|set(extras.SUPPORTED_APIS)

def operation(source_api,params):
 if source_api in extras.SUPPORTED_APIS:return extras.dispatch(source_api,params)
 if source_api in layout.SUPPORTED_APIS:return layout.dispatch(source_api,params)
 if source_api in numeric.SUPPORTED_APIS:return numeric.dispatch(source_api,params)
 return previous.completed_operation(source_api,params)

def _numpy_receipt(value,path=()):
 import numpy as np
 rows=[]
 if isinstance(value,np.ndarray):
  import hashlib
  return [{'path':list(path),'shape':list(value.shape),'dtype':str(value.dtype),'declared_dtype':getattr(value,'declared_dtype',None),'sha256':hashlib.sha256(value.tobytes()).hexdigest()}]
 if isinstance(value,dict):
  for k,v in value.items():rows+=_numpy_receipt(v,path+(str(k),))
 elif isinstance(value,(list,tuple)):
  for i,v in enumerate(value):rows+=_numpy_receipt(v,path+(str(i),))
 return rows

def comparator_factory(seed,invalid_output=ValueError):
 base=native.bare_comparator(seed)
 class FixedComparator(type(base)):
  def _materialize_shared_tensors(self,tf_api,pt_api,tf_case,pt_case):
   self._fixed_api=tf_api
   frozen=getattr(self,'_fixed_source_case',None)
   if frozen is not None:source=copy.deepcopy(frozen)
   else:
    # Fuzz source materializes once; target descriptors must bind to it.
    source,_=super()._materialize_shared_tensors(tf_api,pt_api,tf_case,tf_case)
   self._current_binding_source=copy.deepcopy(source)
   if tf_api in SEMANTIC_APIS:
    target=copy.deepcopy(source);target.update(api=pt_api,_tf_api=tf_api)
    receipt={'mode':'declared_source_semantic_adapter','source_api':tf_api,'target_api':pt_api,
      'source_arrays':_numpy_receipt(source),'target_arrays':_numpy_receipt(target),
      'target_operands_derived_from_source':True,'random_target_materialization':False,
      'note':'Mapping adapter explicitly translates source parameters; target proposal cannot resample or alter source computation.'}
   else:
    try:bound=bind_target_operands(source,pt_case,tf_api,pt_api)
    except BindingError as exc:raise invalid_output('Frozen operand binding rejected: '+str(exc)) from exc
    target=bound.target_case;receipt=bound.receipt
   self._binding_receipts.append(receipt)
   return source,target

  def get_operator_function(self,api_name,framework='tf'):
   if framework=='torch' and getattr(self,'_fixed_api',None) in SEMANTIC_APIS:return operation
   return super().get_operator_function(api_name,framework)

  def prepare_arguments(self,test_case,framework='tf'):
   source_api=test_case.get('_tf_api') or getattr(self,'_fixed_api',None)
   if framework=='torch' and source_api in SEMANTIC_APIS:
    import numpy as np
    def convert(v):
     if isinstance(v,np.ndarray):return self._torch_from_numpy(v)
     if isinstance(v,dict):
      if 'shape' in v:raise invalid_output('Unbound tensor descriptor reached semantic adapter')
      return {k:convert(w) for k,w in v.items()}
     if isinstance(v,list):return [convert(w) for w in v]
     if isinstance(v,tuple):return tuple(convert(w) for w in v)
     return v
    params={k:convert(v) for k,v in test_case.items() if k not in {'api','description','name','source_api'} and not k.startswith('_')}
    kwargs={'source_api':source_api,'params':params}
    check=audit_semantic_prepare(self._current_binding_source,[],kwargs)
    self._preparation_checks.append(check)
    return [],kwargs
   before=getattr(self,'_forbid_target_sampling',False)
   if framework=='torch':self._forbid_target_sampling=True
   try:
    args,kwargs=super().prepare_arguments(test_case,framework)
    if framework=='torch':
     check=audit_native_prepare(self._current_binding_source,args,kwargs,source_api,test_case['api'])
     self._preparation_checks.append(check)
    return args,kwargs
   finally:self._forbid_target_sampling=before

  def generate_numpy_data(self,value):
   if getattr(self,'_forbid_target_sampling',False):raise invalid_output('Target preparation attempted unbound random sampling')
   return super().generate_numpy_data(value)

  def compare_tensors(self,a,b,tolerance=1e-5,pytorch_test_case=None,pytorch_api=''):
   if getattr(self,'_fixed_api',None) in SEMANTIC_APIS:
    return super().compare_tensors(a,b,tolerance,{},'')
   return super().compare_tensors(a,b,tolerance,pytorch_test_case,pytorch_api)
 base.__class__=FixedComparator;base._binding_receipts=[];base._preparation_checks=[]
 return base

def _isolated_runtime(source,prefix):
 tree=ast.parse(source)
 tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module=='__future__')]
 names=set()
 for node in tree.body:
  if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):names.add(node.name)
  if isinstance(node,(ast.Assign,ast.AnnAssign)):
   targets=node.targets if isinstance(node,ast.Assign) else [node.target]
   for t in targets:
    names.update(n.id for n in ast.walk(t) if isinstance(n,ast.Name))
 class Rename(ast.NodeTransformer):
  def visit_Name(self,node):
   if node.id in names:node.id=prefix+node.id
   return node
  def visit_FunctionDef(self,node):
   if node.name in names:node.name=prefix+node.name
   return self.generic_visit(node)
  def visit_ClassDef(self,node):
   if node.name in names:node.name=prefix+node.name
   return self.generic_visit(node)
 return ast.unparse(ast.fix_missing_locations(Rename().visit(tree)))

def export_script(comparator,flat_case,api,framework,path):
 source_api=flat_case.get('_tf_api') or getattr(comparator,'_fixed_api',None)
 if framework!='torch' or source_api not in SEMANTIC_APIS:return native.export_script(comparator,flat_case,api,framework,path)
 import numpy as np
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 _,kwargs=comparator.prepare_arguments(flat_case,'torch');arrays={}
 expression=native.python_expression(kwargs['params'],'torch',arrays)
 check=audit_semantic_export(comparator._current_binding_source,kwargs['params'],arrays,expression)
 comparator._preparation_checks.append({'export_lineage':check})
 np.savez_compressed(path.with_suffix('.npz'),**arrays)
 if source_api in extras.SUPPORTED_APIS:
  runtime=_isolated_runtime(Path(extras.__file__).read_text(encoding='utf-8'),'_extra_');call='_extra_dispatch'
 elif source_api in layout.SUPPORTED_APIS:
  runtime=_isolated_runtime(Path(layout.__file__).read_text(encoding='utf-8'),'_lay_');call='_lay_dispatch'
 elif source_api in numeric.SUPPORTED_APIS:
  runtime=_isolated_runtime(Path(numeric.__file__).read_text(encoding='utf-8'),'_num_');call='_num_dispatch'
 else:
  source='\n\n'.join(inspect.getsource(f) for f in [previous._dtype,previous._pick,previous._ints,previous.bitcast_tensor,previous.completed_operation])
  runtime=_isolated_runtime(source,'_prev_');call='_prev_completed_operation'
 code=('from pathlib import Path\nimport math,sys\nimport numpy as np\nimport torch\n'+runtime+'\n'
       +f'_arrays = np.load(Path({str(path.with_suffix(".npz"))!r}),allow_pickle=False)\n'
       +f'result = {call}({source_api!r},{expression})\n'
       +"print('CORE_EXECUTED',type(result).__name__)\n")
 path.write_text(code,encoding='utf-8');return str(path.resolve())

def create_adapter(client,**kwargs):
 module=load_module('_craft_fix_private_scheduler',EXP/'code/craft_adapter.py')
 comparators=[]
 def factory(seed):
  comp=comparator_factory(seed,module.InvalidModelOutput);comparators.append(comp);return comp
 module.bare_comparator=factory;module.export_script=export_script
 class FixedAdapter(module.CraftAdapter):
  def _request(self,comparator,result,source,target,docs,stage,directory,number):
   meta=self.mapping_details.get(getattr(comparator,'_fixed_api',None),{})
   extra='\nVerified mapping constraints for this revision (source parameters and arrays remain immutable):\n'+json.dumps(meta,ensure_ascii=False)
   return super()._request(comparator,result,source,target,(docs[0],docs[1]+extra),stage,directory,number)
  def run(self,case):
   result=super().run(case)
   receipts=[{'binding':c._binding_receipts,'prepare_and_export':c._preparation_checks} for c in comparators]
   p=self.output_root/case['case_id']/'input_binding_receipts.json';atomic(p,receipts)
   result.update(implementation='native_scheduler_with_verified_mapping_and_frozen_operand_binding_v2',input_binding_receipts=str(p),binding_receipt_count=sum(len(c._binding_receipts) for c in comparators))
   return result
 adapter=FixedAdapter(client,**kwargs);adapter.mapping_details={}
 return adapter

