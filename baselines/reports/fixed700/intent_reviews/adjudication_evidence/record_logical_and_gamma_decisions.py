"""Serialize the root's explicitly inspected decisions; never infer labels from execution."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT_DECISIONS = {
 '06fccca4ca8a9915e054c40d': '两个 int8 操作数 NotEqual(0) 后 LogicalAnd',
 '6914061a22296abb0a996f35': '两个 bool[3] 操作数直接 LogicalAnd',
 'a158c19cf45b23f3d02f9389': '两个 float64 操作数 Cast(bool) 后 LogicalAnd',
 'c0722fe8dfab6082e8ec146a': 'NotEqual(0)/LogicalAnd，经局部 result_bool 返回',
 'c1696dd9e2905bc63cb90e6c': '直接 LogicalAnd(v0,v1)，加载 v2 后未写入',
 'fa5d320d0702bdef430b3047': 'NotEqual/LogicalAnd 后 Identity(name=v2)，命名不构成写回',
 '16fe11a27f085b3e74eac024': 'float64 非零判断、LogicalNot、Cast 到 out 的 int16',
 '2fe239e28b4c1f951c6081f3': 'int8 非零判断、LogicalNot、Cast 到 out 的 int16',
 '8ab0d7ae618ee5eeea216e59': 'int8 Cast(bool)、LogicalNot、Cast(int16)',
 '9120d0b05e5944c70be94d22': 'float64 与 ZerosLike 比较、LogicalNot、Cast(int16)',
 'eb226b0d29609902c25b5705': 'bool[2] LogicalNot 后 Cast(int16)，返回局部 result_int16',
 '521092a59d06a99165dfe8e1': 'bool[3] 直接 LogicalOr，v2 未使用',
 'a0ada29ae9d8cd9265ca7b0d': '两个 int8 操作数 Cast(bool) 后 LogicalOr',
 'b90da0a4fae9a2a7eef53de6': '两个 bool[3] 操作数直接 LogicalOr',
 'c7364053c217ae66a86607a3': '两个 float64 操作数 Cast(bool) 后 LogicalOr，经 result_temp 返回',
 'e4a7e15a330eee84596e3390': '两个 int8 操作数 NotEqual/LogicalOr 后 Cast 到 v2.dtype',
 'ea4795f1bb6fcd728e3fdeac': 'float64 操作数 NotEqual/LogicalOr 后 Cast(bool)',
 '27dc323fc656f669a3d8fb41': 'float64 操作数 NotEqual(0.0)/LogicalXor，name 不构成缓冲写回',
 '4b586d8a214e6a5d63a22b36': 'bool[3] 直接 LogicalXor，已加载 out_tensor 未使用',
 '87b114fad267a7ecf61f9adf': 'bool[3] 直接 LogicalXor，tensor_v2 未使用',
 'b616627e66179e1021fe0ada': 'float64 操作数 NotEqual/LogicalXor，未加载 v2',
 'd461cb315d90dd4ef46efb7d': 'int8 操作数 Cast(bool)/LogicalXor',
 'd8f14c1f6e6874380136ae46': 'int8 操作数 NotEqual/LogicalXor 后 Cast(bool)',
}
manifest = {r['review_id']: r for r in json.loads((BASE/'manifest.json').read_text())['cases']}
probe_path = BASE/'adjudication_evidence/check_logical_out.json'
probe = {r['case_id']:r for r in json.loads(probe_path.read_text())}
path = BASE/'adjudications.jsonl'
prior = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
known = {r['review_id'] for r in prior}

def add(key, label, checklist, rationale, extra):
    if key in known: raise ValueError('Do not overwrite an existing adjudication')
    material = json.loads(Path(manifest[key]['material_path']).read_text())
    paths = list(dict.fromkeys(material['evidence_paths'] + list(map(str,extra))))
    prior.append({'review_id':key, 'reviewer':'root_adjudicator', 'reviewer_kind':'independent_agent',
                  'adjudicator_is_implementation_author':True, 'label':label, 'checklist':checklist,
                  'rationale':rationale, 'evidence_paths':paths,
                  'additional_evidence_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in extra}})

for key, description in OUT_DECISIONS.items():
    record = probe[manifest[key]['case_id']]
    before = record['inputs_before'][record['out_key']]
    rationale = (f"已独立阅读本目标完整可执行代码：{description}，没有任何输出缓冲赋值。"
                 f"独立源端探针确认 out 原 shape={before['shape']}、值={before['values']}，"
                 f"调用后 shape={record['out_after_shape']}、值={record['out_after_values']}，result 就是 out。"
                 f"目标保留这组冻结输入的核心真值计算与返回 {record['returned_dtype']}{record['returned_shape']}，"
                 "但没有保留上述可变状态。源程序未在返回后观察 out 状态或别名；现有规范对未后续观察的 out 副作用是否属于核心前向测试意图存在范围歧义。"
                 "与 chain_matmul 的同类分歧采用一致处理，裁定 uncertain，不计入 P，也不声称已经证明 changed。")
    checklist = {'core_operation':'pass', 'tensor_data_and_structure':'uncertain', 'parameters':'uncertain',
                 'boundary_condition':'uncertain' if before['shape'] != record['out_after_shape'] else 'pass',
                 'property_assertions':'not_applicable', 'no_bypass':'pass'}
    add(key,'uncertain',checklist,rationale,[probe_path,Path(__file__).with_name('check_logical_out.py')])

origin = BASE/'adjudication_evidence/pytorch_v2.7.1_UnaryOps.source.json'
origin.write_text(json.dumps({'url':'https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/aten/src/ATen/native/UnaryOps.cpp',
                              'version':'v2.7.1','relevant_lines':[826,848]},indent=2)+'\n')
add('e7414835b8064896fcc425b4','preserved',
    {'core_operation':'pass','tensor_data_and_structure':'pass','parameters':'pass',
     'boundary_condition':'pass','property_assertions':'not_applicable','no_bypass':'pass'},
    '本例固定 p=1、float64[5]，其中四项为负非整数。文档对负域不承诺一般定义，但本轮审核的是固定版本实际前向计算。'
    '已核对 PyTorch v2.7.1 原生 UnaryOps.cpp 826–848：仅检查非 bool 与 p>=1；p=1 时 arange 仅含0、常量项为0，实际计算就是 lgamma(input)。'
    '目标直接调用 tf.math.lgamma，保留 float64[5]、冻结负非整数及输入依赖，没有裁剪、替换或读取源输出。'
    '结合固定实现而非只看数值相近，裁定本版本本例 preserved；不外推为域外跨版本 API 合约等价。',
    [origin,origin.with_name('pytorch_v2.7.1_UnaryOps.cpp')])
path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in prior))
print('added',len(OUT_DECISIONS)+1,'total',len(prior))
