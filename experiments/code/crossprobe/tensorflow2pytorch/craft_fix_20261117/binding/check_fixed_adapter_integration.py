"""Read-only old fixtures through new prepare/export; no migrated core execution."""
import ast,hashlib,json,sys
from pathlib import Path
import numpy as np
FIX=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(FIX/'code'));sys.path.insert(0,str(FIX/'binding'))
from fix_common import native,FULL,read
from fixed_adapter import comparator_factory,export_script,SEMANTIC_APIS
from integration_audit import audit_semantic_prepare,audit_semantic_export,audit_native_prepare,audit_serialized_parameters

cases=read(FULL/'results/f1/campaign.json')['cases'];checks=[]
out=Path(__file__).parent/'validation/integration';out.mkdir(parents=True,exist_ok=True)
targets={142:'torch.linalg.solve_triangular',776:'torch.einsum',572:'torch.nn.functional.softsign',575:'torch.nn.functional.pixel_unshuffle',678:'torch.permute'}
for i,pt_api in targets.items():
 c=cases[i];source=native.load_frozen_case(c)
 comp=comparator_factory(c['seed']);comp._fixed_source_case=source
 proposal=dict(source,api=pt_api,_tf_api=c['tf_api'])
 src,target=comp._materialize_shared_tensors(c['tf_api'],pt_api,source,proposal)
 args,kwargs=comp.prepare_arguments(target,'torch')
 semantic=c['tf_api'] in SEMANTIC_APIS
 prepared=(audit_semantic_prepare(source,args,kwargs) if semantic else
           audit_native_prepare(source,args,kwargs,c['tf_api'],pt_api))
 params=kwargs['params'] if semantic else {'args':list(args),'kwargs':kwargs}
 arrays={};expression=native.python_expression(params,'torch',arrays)
 serialized=(audit_semantic_export(source,params,arrays,expression) if semantic else
             audit_serialized_parameters(params,arrays,expression))
 code=export_script(comp,target,pt_api,'torch',out/f'{i:04d}_target.py')
 tree=ast.parse(Path(code).read_text(encoding='utf-8'))
 value=next(n.value for n in tree.body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='result' for t in n.targets))
 actual_expr=(ast.unparse(value.args[1]) if semantic else
              ast.unparse(ast.Dict(keys=[ast.Constant('args'),ast.Constant('kwargs')],
                        values=[ast.List(elts=value.args,ctx=ast.Load()),
                          ast.Dict(keys=[ast.Constant(k.arg) for k in value.keywords],values=[k.value for k in value.keywords])])) )
 with np.load(Path(code).with_suffix('.npz'),allow_pickle=False) as stored:
  persisted=(audit_semantic_export(source,params,stored,actual_expr) if semantic else
             audit_serialized_parameters(params,stored,actual_expr))
 checks.append({'case_index':i,'source_api':c['tf_api'],'prepared':prepared,'in_memory_export':serialized,
                'persisted_export':persisted,'target_path':code,'core_program_executed':False})
report={'passed':True,'checks':checks,'model_api_calls':0,'target_programs_executed':False,
        'scope':'Existing four fixtures are offline engineering checks, not retry result counts'}
(out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'passed':True,'cases':[v['case_index'] for v in checks],'model_api_calls':0,'target_programs_executed':False}))
