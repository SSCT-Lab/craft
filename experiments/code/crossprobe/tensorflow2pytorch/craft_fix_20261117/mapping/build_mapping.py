"""Emit only this module's detailed numeric mapping increments, no model calls."""
if __name__!='__main__':raise RuntimeError('build_mapping.py is a command-line build step, not runtime')
import csv,hashlib,json
from pathlib import Path
import mapping_v2 as runtime
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
qa=json.loads((HERE/'numeric_frozen_qa.json').read_text(encoding='utf-8'))
assert qa['case_count']==32 and all(v['comparison_passed'] for v in qa['comparisons'])
assert (HERE/'test_mapping_v2.log').read_text(encoding='utf-8-sig').rstrip().endswith('OK')
entries={}
for api,detail in sorted(runtime.MAPPING_DETAILS.items()):
 row=dict(detail)
 row.update(source_api=api,status='conditional_supported',source_doc='https://www.tensorflow.org/api_docs/python/'+api.replace('.','/'),
   target_doc='https://pytorch.org/docs/stable/generated/'+detail['principal']+'.html',
   parameters='Frozen source parameter names and concrete tensors; no descriptor materialization or source resampling.',
   outputs=detail['parameter_and_output_semantics'],runtime_sha256=sha(HERE/'mapping_v2.py'))
 entries[api]=row
unsupported={api:dict(source_api=api,status='unsupported',principal=None,reason=reason) for api,reason in runtime.UNSUPPORTED_DETAILS.items()}
payload={'schema_version':1,'variant':'craft_numeric_mapping_repair_v2','supported_api_count':len(entries),'entries':entries,'unsupported':unsupported,
 'runtime_path':str(HERE/'mapping_v2.py'),'runtime_sha256':sha(HERE/'mapping_v2.py'),'uses_crossprobe_mapping':False,
 'framework_contract':'Pinned TensorFlow2.20 installed public implementations/docs; runtime uses only PyTorch2.7.1+cpu/math.',
 'validated_tests':{'test_script':str(HERE/'test_mapping_v2.py'),'test_script_sha256':sha(HERE/'test_mapping_v2.py'),'test_log_sha256':sha(HERE/'test_mapping_v2.log'),'suite_passed':True,'suite_test_count':15,'source':'Independent mathematical and frozen-input differential QA; not migration measurements','numeric_frozen_qa':str(HERE/'numeric_frozen_qa.json'),'numeric_frozen_qa_sha256':sha(HERE/'numeric_frozen_qa.json'),'model_requests':0},
 'scope':'Increment to be merged with frozen original mappings and other repaired modules; not a complete210-API table. Every domain condition remains explicit.',
 'references':[
  {'url':'https://www.tensorflow.org/api_docs/python/tf/signal/dct','local_primary':'D:/anaconda3/envs/tf_env/Lib/site-packages/tensorflow/python/ops/signal/dct_ops.py'},
  {'url':'https://www.tensorflow.org/api_docs/python/tf/signal/linear_to_mel_weight_matrix','local_primary':'D:/anaconda3/envs/tf_env/Lib/site-packages/tensorflow/python/ops/signal/mel_ops.py'},
  {'url':'https://www.tensorflow.org/api_docs/python/tf/linalg/tridiagonal_matmul','local_primary':'D:/anaconda3/envs/tf_env/Lib/site-packages/tensorflow/python/ops/linalg/linalg_impl.py'},
  {'url':'https://www.tensorflow.org/api_docs/python/tf/math/approx_max_k','note':'Exact stable top-k is a recall1 shared functional implementation only when aggregate_to_topk=True; nonaggregated approximate candidate-set behavior is not claimed.'},
 ]}
(HERE/'mapping_increment.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
with (HERE/'mapping_increment.csv').open('w',encoding='utf-8-sig',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=['source_api','principal','status','conditions','parameter_and_output_semantics','source_doc','target_doc']);writer.writeheader()
 for row in entries.values():writer.writerow({k:row[k] for k in writer.fieldnames})
print(json.dumps({'supported_count':len(entries),'unsupported_count':len(unsupported),'runtime_sha256':payload['runtime_sha256'],'output':str(HERE/'mapping_increment.json')}))

