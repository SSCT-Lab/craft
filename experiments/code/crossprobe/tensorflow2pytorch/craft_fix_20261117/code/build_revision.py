"""Build the detailed mapping table and immutable failed-only source manifest."""
import argparse,csv,io,json,inspect
from pathlib import Path
from fix_common import ROOT,EXP,EXT,FULL,OLD,read,sha,atomic,fixture_ok
import mapping_v2 as numeric
import legacy_layout as layout
import semantic_extras

def prepare():
 cfg=read(ROOT/'configs/retry.json');oldmap=read(EXT/'inputs/craft_mapping_completed.json')
 audit=read(EXT/'inputs/craft_mapping_audit.json');oldentries={v['source_api']:v for v in audit['entries']}
 mappings=dict(oldmap['mappings']);details={};records=[]
 extras=dict(numeric.MAPPING_DETAILS);extras.update(layout.MAPPING_DETAILS)
 extras.update(semantic_extras.MAPPING_DETAILS)
 for api,e in sorted(oldentries.items()):
  detail={'source_api':api,'previous_target':oldmap['mappings'].get(api),
    'source_documentation':'https://www.tensorflow.org/api_docs/python/'+api.replace('.','/'),
    'source_parameter_names':True,'source_data_policy':'Frozen source operands; semantic-role binding, never sample target descriptors.'}
  if api in extras:
   detail.update(extras[api]);detail.update(enabled=True,target_api=extras[api]['principal'],
      status='revised_source_semantic_adapter',old_target_replaced=mappings.get(api)!=extras[api]['principal'])
   mappings[api]=extras[api]['principal']
  elif api in mappings:
   detail.update(enabled=True,target_api=mappings[api],status='previous_completion_retained' if api in oldmap['addition_sources'] else 'existing_native_retained_with_binding_guard',
     conditions=e.get('reason',''),review_limit='No blanket new proof of all signatures. Explicit mapping/domain limitations remain visible.')
  else:
   detail.update(enabled=False,target_api=None,status='unsupported_or_unimplemented_shared_domain',
     reason=numeric.UNSUPPORTED_DETAILS.get(api,e.get('reason','No validated Torch counterpart/bridge.')))
  details[api]=detail;records.append(detail)
 assert len(records)==210
 atomic(ROOT/'inputs/mapping_v2.json',{'schema_version':2,'variant':cfg['variant'],'mappings':mappings,'details':details,
    'source_api_count':210,'enabled_mapping_count':len(mappings),'newly_mapped':sorted(set(mappings)-set(oldmap['mappings'])),
    'source_semantic_adapter_count':len(extras),'unsupported_count':210-len(mappings),'previous_mapping_sha256':sha(EXT/'inputs/craft_mapping_completed.json')})
 stream=io.StringIO(newline='');stream.write('\ufeff')
 fields=['tensorflow_api','pytorch_api','status','conditions','parameter_semantics','output_semantics','binding_policy','reason']
 writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
 def cell(v):return json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else (v or '')
 for e in records:
  writer.writerow({'tensorflow_api':e['source_api'],'pytorch_api':e['target_api'],'status':e['status'],
   'conditions':cell(e.get('conditions')),'parameter_semantics':cell(e.get('parameter_layout',e.get('parameter_and_output_semantics',''))),
   'output_semantics':cell(e.get('output',e.get('parameter_and_output_semantics',''))),'binding_policy':e['source_data_policy'],
   'reason':e.get('reason',e.get('review_limit',''))})
 (ROOT/'inputs/craft_mapping_repaired_v2.csv').write_text(stream.getvalue(),encoding='utf-8',newline='')
 campaign=read(OLD/'campaign.json');prior=read(OLD/'records_all.json')
 previous={r['case_id']:r for r in prior if r['group']=='craft_completed_map'}
 cases=[]
 for index,c in enumerate(campaign['cases']):
  if previous[c['case_id']]['executable']:continue
  assert fixture_ok(c),'Frozen source fixture differs'
  c=dict(c);c.update(original_case_index=index,previous_record_status=previous[c['case_id']]['status'],pytorch_api=mappings.get(c['tf_api']))
  c['craft_mapping']=details[c['tf_api']];cases.append(c)
 assert len(cases)==cfg['expected_cases']==219
 atomic(ROOT/'inputs/retry_cases.json',cases)
 docs=read(FULL/'data/craft_docs.json')['apis'];lookup={k:v.get('doc','') if isinstance(v,dict) else v for k,v in docs.items()}
 import torch
 for target in set(mappings.values()):
  if not lookup.get(target):
   obj=torch
   try:
    for name in target.split('.')[1:]:obj=getattr(obj,name)
    lookup[target]=inspect.getdoc(obj) or ('Reviewed PyTorch primitive '+target)
   except AttributeError:raise ValueError('Mapping principal not present in fixed Torch runtime: '+target)
 atomic(ROOT/'inputs/documentation.json',lookup)
 atomic(ROOT/'inputs/preparation.json',{'N':len(cases),'previous_success_N':586,'previous_unmapped_N':sum(c['previous_record_status']=='unmapped' for c in cases),
  'source_campaign_sha256':sha(OLD/'campaign.json'),'previous_records_sha256':sha(OLD/'records_all.json'),
  'case_ids':[c['case_id'] for c in cases],'source_fixtures':{c[p]:c[h] for c in cases for p,h in [('source_code_path','source_sha256'),('inputs_path','inputs_sha256'),('frozen_case_path','frozen_case_sha256'),('source_inputs_path','source_inputs_sha256')]}})
 print(json.dumps({'prepared_N':len(cases),'enabled_mappings':len(mappings),'newly_mapped':sorted(set(mappings)-set(oldmap['mappings']))},ensure_ascii=False))

def freeze():
 p=read(ROOT/'inputs/preparation.json');checks=read(ROOT/'validation/integration_verification.json')
 assert checks['passed'] and checks['real_http_requests']==0
 assert all(sha(f)==h for f,h in checks['code_hashes'].items()),'Runtime code changed after integration validation'
 assert sha(OLD/'campaign.json')==p['source_campaign_sha256'] and sha(OLD/'records_all.json')==p['previous_records_sha256']
 files=list((ROOT/'code').glob('*.py'))+[ROOT/'configs/retry.json']+list((ROOT/'inputs').glob('*.json'))+[ROOT/'inputs/craft_mapping_repaired_v2.csv']
 files +=[ROOT/'mapping/mapping_v2.py',ROOT/'semantics/legacy_layout.py',ROOT/'binding/frozen_binding.py',ROOT/'binding/integration_audit.py']
 # These original modules and runtime facts are read-only dependencies.
 for n in ['prepare_data.py','craft_adapter.py','execution.py','intent.py','qwen_client.py','common.py']:files.append(EXP/'code'/n)
 files +=[FULL/'code/run_full.py',FULL/'code/export_review_batches.py',EXT/'code/craft_mapping_completion.py',EXP/'data/snapshots/llm_enhanced_compare.py',
   EXP/read(ROOT/'configs/retry.json')['base_protocol'],OLD/'campaign.json',OLD/'records_all.json',
   EXT/'inputs/craft_mapping_completed.json',EXT/'inputs/craft_mapping_audit.json']
 locks={str(f.resolve()):sha(f) for f in files};locks.update(p['source_fixtures'])
 ready={'schema_version':1,'passed':True,'N':219,'artifact_lock':locks,'source_campaign_sha256':p['source_campaign_sha256'],
  'verification_sha256':sha(ROOT/'validation/integration_verification.json'),'real_http_requests':0}
 dest=ROOT/'READY.json';assert not dest.exists(),'Frozen revision already exists'
 atomic(dest,ready);print(json.dumps({'ready':True,'locked_files':len(locks),'N':219}))

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');args=parser.parse_args()
 freeze() if args.freeze else prepare()
