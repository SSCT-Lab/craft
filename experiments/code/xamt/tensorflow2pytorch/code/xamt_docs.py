"""Recover callable metadata from frozen public runtime documentation, not CRAFT mappings."""
from __future__ import annotations
import ast
from dataclasses import asdict
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SINGLE_INPUT_STATELESS = {'ReLU','ReLU6','Sigmoid','Tanh','Softmax','LogSoftmax','ELU','LeakyReLU','GELU','SiLU','Identity','Flatten','Unflatten','Softplus','Hardtanh'}

def infer_type(name, annotation='', default=None, description=''):
    # Never infer Tensor from an incidental mention of "input tensor" in a
    # scalar parameter's prose. Explicit scalar annotations take precedence.
    annotation=str(annotation).lower()
    if 'bool' in annotation: return 'bool'
    if 'int' in annotation: return 'int'
    if 'float' in annotation: return 'float'
    if 'tensor' in annotation: return 'Tensor'
    if isinstance(default, bool) or name in {'keepdims','keepdim','keep_dims','stable','descending','inplace','training'}: return 'bool'
    if name in {'shape','size','output_shape','dims','perm','multiples','paddings'}: return 'Shape'
    if isinstance(default, int) or name in {'axis','dim','axes','k','n','depth','num','num_segments','dimension'}: return 'int'
    if isinstance(default, float) or name in {'alpha','beta','eps','epsilon','min','max'}: return 'float'
    if isinstance(default, str): return 'str'
    head=description.lower().strip().replace('`','')
    head=re.sub(r'^(?:a|an|the)\s+','',head)
    for pattern,typ in [(r'bool(?:ean)?\b','bool'),(r'int(?:eger)?\b','int'),(r'float(?:ing)?\b','float'),(r'(?:tf\.)?tensor\b','Tensor'),(r'str(?:ing)?\b','str')]:
        if re.match(pattern,head): return typ
    if name in {'x','y','a','b','input','other','values','indices','condition','params','data','matrix','mat1','mat2','tensors'}: return 'Tensor'
    return 'unknown'

def parameter_descriptions(doc):
    out = {}
    for line in doc.splitlines():
        m = re.match(r'^\s*([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?\s*:\s*(.*)', line)
        if m: out[m[1]] = (m[2] or '') + ' ' + m[3]
    return out

def parse_parameters(row):
    """Parse all documented overloads; opaque builtins stay opaque, never invented."""
    doc = row.get('doc','')
    descriptions = parameter_descriptions(doc)
    raw = [row.get('signature','')]
    # Builtins expose overloads in their official docstring.
    leaf = row['api'].rsplit('.',1)[-1]
    for m in re.finditer(r'(?:^|\n)\s*(?:\.\. function::\s*)?' + re.escape(leaf) + r'(\([^\n]*\))', doc):
        raw.append(m[1])
    variants = []
    for signature in dict.fromkeys(raw):
        if not signature or signature in {'(*args, **kwargs)','(self, *args, **kwargs)'}: continue
        try:
            args = ast.parse('def f' + signature.split(' -> ')[0] + ':\n pass').body[0].args
        except (SyntaxError, ValueError): continue
        params = []
        ordinary = list(args.posonlyargs) + list(args.args)
        defaults = [None] * (len(ordinary)-len(args.defaults)) + list(args.defaults)
        entries = [(p,d,'POSITIONAL_ONLY' if i<len(args.posonlyargs) else 'POSITIONAL_OR_KEYWORD') for i,(p,d) in enumerate(zip(ordinary,defaults))]
        entries += [(p,d,'KEYWORD_ONLY') for p,d in zip(args.kwonlyargs,args.kw_defaults)]
        for p, d, kind in entries:
            if p.arg in {'self','cls'}: continue
            try: default = ast.literal_eval(d) if d is not None else None
            except (ValueError, TypeError): default = None
            # Some compiled PyTorch signatures omit defaults while their
            # official argument documentation explicitly marks them optional.
            documented_optional=bool(re.search(r'\boptional\b',descriptions.get(p.arg,''),re.I))
            params.append({'name':p.arg,'type':infer_type(p.arg,ast.unparse(p.annotation) if p.annotation else '',default,descriptions.get(p.arg,'')),
                           'required':d is None and not documented_optional,'kind':kind})
        if args.vararg or args.kwarg:
            if args.vararg: params.append({'name':args.vararg.arg,'type':'unknown','required':False,'kind':'VAR_POSITIONAL'})
            if args.kwarg: params.append({'name':args.kwarg.arg,'type':'unknown','required':False,'kind':'VAR_KEYWORD'})
        if params not in variants: variants.append(params)
    return variants

def build_catalog(path=None):
    source = Path(path or ROOT/'data_public_docs.snapshot.json')
    payload = json.loads(source.read_text(encoding='utf-8'))
    references, candidates, opaque = [], [], []
    for name, row in sorted(payload['apis'].items()):
        is_torch = name.startswith('torch.') and (name.count('.')==1 or (name.startswith('torch.nn.') and name.count('.')==2))
        is_tf = name.startswith('tf.') and not any(s.startswith('_') for s in name.split('.'))
        if not (is_torch or is_tf): continue
        variants = parse_parameters(row)
        if is_torch and row.get('kind')=='class' and name.startswith('torch.nn.') and name.rsplit('.',1)[-1] not in SINGLE_INPUT_STATELESS:
            opaque.append(name + ':unrecoverable_forward_or_frozen_state_recipe')
            continue
        if not variants:
            opaque.append(name)
        for i, params in enumerate(variants):
            if row.get('kind')=='class' and is_torch and name.startswith('torch.nn.'):
                params = params + [{'name':'input','type':'Tensor','required':True,'kind':'FORWARD'}]
            record = {'name':name,'description':row.get('doc','')[:12000], 'parameters':params,
                      'framework':'torch' if is_torch else 'tensorflow', 'kind':row.get('kind','function'),
                      'variant':i,'document_sha256':row.get('doc_sha256')}
            (references if is_torch else candidates).append(record)
    return {'references': references, 'candidates': candidates, 'opaque_apis':opaque,
            'source':str(source), 'torch_version':payload['torch_version'], 'tensorflow_version':payload['tensorflow_version'],
                      'scope':'2025 torch/torch.nn reference, TensorFlow candidate; current frozen runtime docs, no CRAFT target mapping'}
