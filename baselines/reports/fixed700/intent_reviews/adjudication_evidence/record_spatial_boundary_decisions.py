"""Record individually inspected Gandalf layout-boundary decisions as reviews arrive."""
import hashlib
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[3]
DECISIONS={
 '7663c64d7c50e76ceb0cc0e2':'AvgPool1d kernel3/stride2/VALID，NCL[2,3,8]；输出两个轴都长3，形状相同仍需区分轴语义',
 '14797418a1eaaf34bba72306':'AvgPool3d kernel[3,2,2]/stride[2,1,2]/VALID，NCDHW[2,3,8,8,8]',
 'e6c36edd18c6dc01dbb0d99c':'UpsamplingNearest2d scale_factor2；原生UpSampling2D size[2,2]/nearest，NCHW[2,3,8,8]，整数倍最近邻复制保持',
 '2f4f37b68447bbf3b8a73040':'ZeroPad2d padding2；原生ZeroPadding2D 上下左右各补2个零，NCHW[2,3,8,8]',
 'fce6ade762c532f8984dcc72':'ZeroPad2d padding[1,1,2,0]；原生ZeroPadding2D ((2,0),(1,1)) 保留上下左右的对应，NCHW[2,3,8,8]',
 '303e286c3c904a4ed7a98fc1':'functional.adaptive_avg_pool2d output_size1；NCHW[16,100,4,4]以pool4×4/stride4/VALID求整个空间均值',
 '3b15992ebe1fc100cf6c0644':'functional.adaptive_avg_pool2d output_size1；NCHW[80,100,4,4]以pool4×4/stride4/VALID求整个空间均值',
 'b164bd2dd486ce6cd23c81b0':'functional.adaptive_avg_pool2d output_size1；NCHW[128,100,4,4]以pool4×4/stride4/VALID求整个空间均值',
 '68c404f64e75efc4ee8c1dbd':'functional.avg_pool1d kernel3/stride2/padding0/ceil_mode=False；NCL[20,16,50]，无padding时count_include_pad=True不改变除数',
 'c383907b8d8a6c43c4667de6':'functional.avg_pool1d kernel[3]/stride[2]/padding[0]/ceil_mode=False；NCL[1,1,7]，无padding时count_include_pad=True不改变除数',
 '80a2a6897199a661bb6d6bd2':'functional.avg_pool3d kernel[2,1,1]/stride1/padding0/ceil_mode=False/divisor_override=None；NCDHW[32,1,6,24,24]的VALID平均窗对应',
 '887cb078967ac2e33589b7a9':'functional.avg_pool3d kernel[2,1,1]/stride[2,1,2]/padding0/ceil_mode=False/divisor_override=None；NCDHW[16,1,6,7,343]的VALID平均窗对应',
}
finalized={r['review_id']:r for r in json.loads((BASE/'finalized_programs.json').read_text())}
manifest={r['review_id']:r for r in json.loads((BASE/'manifest.json').read_text())['cases']}
path=BASE/'adjudications.jsonl'
prior=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
known={r['review_id'] for r in prior}; added=[]
for key,description in DECISIONS.items():
 if key in known or finalized[key]['review_status']!='disagreement': continue
 reviews=finalized[key]['reviewers']
 assert {r['label'] for r in reviews}=={'changed','uncertain'}
 assert all(r['checklist']['core_operation']=='pass' and r['checklist']['no_bypass']=='pass' for r in reviews)
 m=json.loads(Path(manifest[key]['material_path']).read_text());b=json.loads(m['target_program_or_binding'])
 binding=next(Path(s) for s in m['evidence_paths'] if s.endswith('/binding.json'))
 extra=[binding.with_name(n) for n in ['source_layout_outputs.json','source_layout_outputs.npz','target_outputs.json','target_outputs.npz']]
 extra.append(ROOT/'experiments/code/gandalf/src/gandalf_baseline/pytorch2tensorflow/native_worker.py')
 raw=json.loads(extra[2].read_text())[0];logical=json.loads(extra[0].read_text())[0]
 with np.load(extra[3]) as a,np.load(extra[1]) as c:
  assert np.array_equal(a['output_0'].transpose(np.argsort(b['torch_to_tensorflow_permutation'])),c['output_0'],equal_nan=True)
 added.append({'review_id':key,'reviewer':'root_adjudicator','reviewer_kind':'independent_agent','adjudicator_is_implementation_author':True,
 'label':'uncertain','checklist':{'core_operation':'pass','tensor_data_and_structure':'uncertain','parameters':'pass','boundary_condition':'pass','property_assertions':'not_applicable','no_bypass':'pass'},
 'rationale':f"独立核对完整源、原生构造器与执行后处理：{description}；本例输入/计算为float32，原生核心保持，模块无可学习state。实际 raw 输出shape={raw['shape']}，另存的逆布局输出shape={logical['shape']}；已核对后者确为前者按绑定逆置换，不是缺少后处理，也不是借助源输出求答案。但该副本用于诊断且 execute 返回执行记录，冻结规范未唯一指定正式输出artifact边界。保留结构范围歧义 uncertain，不计入 P；这不构成数值不一致或算子核心错误的证明。",
 'evidence_paths':list(dict.fromkeys(m['evidence_paths']+list(map(str,extra)))),
 'additional_evidence_sha256':{str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in extra}})
with path.open('a') as f:
 for r in added:f.write(json.dumps(r,ensure_ascii=False)+'\n')
print('added',len(added),'spatial decisions; remaining',len(set(DECISIONS)-known-{r['review_id'] for r in added}))
