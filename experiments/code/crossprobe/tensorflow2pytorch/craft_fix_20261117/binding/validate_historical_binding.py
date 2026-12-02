"""Offline binding replay of saved proposals. Does not execute migrated targets."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
FIX=Path(__file__).resolve().parents[1];FULL=FIX.parent/'full3_20261117'
sys.path.insert(0,str(FIX))
from binding import BindingError,canonical_source_case,bind_target_operands
campaign=json.loads((FULL/'results/f1/campaign.json').read_text(encoding='utf-8'))
inventory=FULL/'validation/intent_data_binding_analysis_20261117.json'
rows=json.loads(inventory.read_text(encoding='utf-8'));results=[]
for row in rows:
 c=campaign['cases'][row['case_index']]
 encoded=json.loads(Path(c['frozen_case_path']).read_text(encoding='utf-8'))
 with np.load(c['inputs_path'],allow_pickle=False) as arrays:
  source=canonical_source_case(encoded,arrays)
 proposal=row['pytorch_proposal']
 result={'case_index':row['case_index'],'case_id':c['case_id'],'source_api':c['tf_api'],
         'proposal_response_path':row['proposal_response_path'],
         'proposal_response_sha256':hashlib.sha256(Path(row['proposal_response_path']).read_bytes()).hexdigest()}
 try:
  bound=bind_target_operands(source,proposal,c['tf_api'],proposal['api'])
  result.update(binding_result='frozen_operands_bound',receipt=bound.receipt)
 except BindingError as exc:
  result.update(binding_result='rejected_without_sampling',code=exc.code,reason=str(exc))
 results.append(result)
report={'purpose':'Saved-proposal input binding regression, not migration-result rerun',
        'target_programs_executed':False,'model_api_calls':0,'old_artifacts_written':False,
        'input_inventory_path':str(inventory),'input_inventory_sha256':hashlib.sha256(inventory.read_bytes()).hexdigest(),
        'counts':dict(Counter(v['binding_result'] for v in results)),'cases':results}
out=Path(__file__).parent/'validation/historical_bindings.json';out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'counts':report['counts'],'cases':[{'index':v['case_index'],'result':v['binding_result'],'code':v.get('code')} for v in results]},ensure_ascii=False))
