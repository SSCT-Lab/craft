"""Fetch and verify the upstream interpreter sources used by the experiments."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CONFIG = PACKAGE_ROOT / 'config'
LOCK_PATH = CONFIG / 'upstream.lock.json'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def external_output(path):
    path = path.resolve()
    if path.is_relative_to(PACKAGE_ROOT):
        raise ValueError(f'Use an output directory outside the Gandalf source tree: {path}')
    return path


def replace_required(text,old,new):
    if old not in text:
        raise ValueError("upstream patch context changed: "+old)
    return text.replace(old,new)


def apply_compatibility(path, root):
    raw=path.read_bytes()
    newline="\r\n" if b"\r\n" in raw else "\n"
    text=raw.decode("utf-8-sig").replace("\r\n","\n")
    original=text
    rel=path.relative_to(root).as_posix()
    if "jittor" in rel.lower() or rel.startswith("trials/classical/"):
        return
    tree=ast.parse(text)
    lines=text.splitlines(keepends=True)
    for node in tree.body:
        jittor_import=(isinstance(node,ast.Import) and any("jittor" in n.name.lower() for n in node.names)) or (
            isinstance(node,ast.ImportFrom) and ("jittor" in (node.module or "").lower() or any("jittor" in n.name.lower() for n in node.names)))
        if jittor_import:
            if isinstance(node,ast.Import) and any("jittor" not in n.name.lower() for n in node.names):
                raise ValueError("mixed import needs explicit review: "+rel)
            for index in range(node.lineno-1,node.end_lineno):
                lines[index]="# TF/PT compatibility: disabled Jittor dependency. "+lines[index]
    text="".join(lines)
    if rel=="src/model_json.py":
        text=replace_required(text,"        'PyTorch': TorchInterpreter(),\n        'Jittor': JittorInterpreter()", "        'PyTorch': TorchInterpreter()\n        # Jittor interpreter disabled for the TF/PT experiment.")
        text=replace_required(text,'torch.device("cuda:0")','torch.device("cuda:0" if torch.cuda.is_available() else "cpu")')
        text=replace_required(text,'device="cuda")','device="cuda" if torch.cuda.is_available() else "cpu")')
        text=replace_required(text,'            return res.numpy()','            return res.detach().cpu().numpy() if self.framework == \'PyTorch\' else res.numpy()')
    if rel=="src/grammar/top_level_checker.py":
        text=replace_required(text,"framework_allowed = ['TensorFlow', 'PyTorch', 'Jittor']","framework_allowed = ['TensorFlow', 'PyTorch']")
    if rel=="src/train_process/tf/normal.py":
        text=replace_required(text,".reset_states()",".reset_state()")
    if rel in {"trials/dqn/dqn.py","trials/dqn/random_select.py"}:
        text=replace_required(text,"from preliminary_trials.env.cnn import CNNEnvironment\n", "# CNNEnvironment is required by the full search entry, not by reusable components.\n")
        text=replace_required(text,"if __name__ == '__main__':\n", "if __name__ == '__main__':\n    from preliminary_trials.env.cnn import CNNEnvironment\n")
        text="\n".join("# TF/PT compatibility: retain caller device configuration. "+line if line.startswith('os.environ["CUDA_') else line for line in text.split("\n"))
    if rel=="trials/dqn/dqn.py":
        text=replace_required(text,"    jittor.flags.use_cuda = 1","    # Jittor CUDA initialization disabled for the TF/PT experiment.")
        text=replace_required(text,"shape=(self.obs_n)","shape=(self.obs_n,)")
        text=replace_required(text,"    jittor_meta = len(os.listdir(root_path + '/meta/jittor'))\n", "    # Jittor metadata pool is not part of this two-framework run.\n")
        text=replace_required(text,"    jittor_w = len(os.listdir(root_path + '/weights/jittor'))\n", "    # Jittor weights pool is not part of this two-framework run.\n")
        text=replace_required(text,"if tf_meta == torch_meta == jittor_meta == tf_w == torch_w == jittor_w:","if tf_meta == torch_meta == tf_w == torch_w:")
    if text!=original:
        ast.parse(text,filename=rel)
        bom=b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
        path.write_bytes(bom+text.replace("\n",newline).encode("utf-8"))


def locked_path(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name:
        raise ValueError(f'Invalid relative upstream path: {name}')
    return root.joinpath(*rel.parts)


def verify_engine(engine, lock):
    for row in lock['files']:
        source = locked_path(engine, row['path'])
        if not source.is_file() or file_hash(source) != row['working_sha256']:
            raise ValueError(f'Missing or changed compatible Gandalf source: {source}')
    return {'commit': lock['commit'], 'files_verified': len(lock['files'])}


def fetch(output, local_source=None):
    """Keep originals next to the compatible engine in an external cache."""
    lock = read_json(LOCK_PATH)
    output = external_output(output)
    original = output / 'original'
    engine = output / 'engine'

    def retrieve(row):
        name = row['path']
        path = locked_path(original, name)
        if path.is_file():
            raw = path.read_bytes()
        elif local_source is not None:
            raw = locked_path(local_source, name).read_bytes()
        else:
            repo = lock['repository'].removeprefix('https://github.com/')
            url = (f'https://raw.githubusercontent.com/{repo}/{lock["commit"]}/'
                   f'{quote(name)}')
            request = Request(url, headers={'User-Agent': 'CRAFT-experiment-reproduction'})
            with urlopen(request, timeout=45) as response:
                raw = response.read(row['bytes'] + 1)
        blob = f'blob {len(raw)}\0'.encode('ascii') + raw
        if (len(raw) != row['bytes'] or hashlib.sha1(blob).hexdigest() != row['git_blob_sha1']
                or hashlib.sha256(raw).hexdigest() != row['sha256']):
            raise ValueError(f'Original upstream source differs from the lock: {name}')
        return row, path, raw

    with ThreadPoolExecutor(max_workers=8) as workers:
        for row, path, raw in workers.map(retrieve, lock['files']):
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.name + '.part')
                temporary.write_bytes(raw)
                temporary.replace(path)
            target = locked_path(engine, row['path'])
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            if file_hash(target) != row['working_sha256'] and target.read_bytes() == raw:
                apply_compatibility(target, engine)
    verify_engine(engine, lock)
    return engine


def registry(engine):
    """Read the fixed native registry without loading either framework."""
    path = engine / 'src/configuration/ops/methods_table.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'methods_table' for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f'Unable to read the Gandalf operator registry: {path}')


def layout_permutations(engine):
    """Read the pinned upstream layout declaration without loading training code."""
    path = engine / 'src/model_json.py'
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    model = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ModelJSON'), None)
    if model:
        for node in model.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == 'dim_convert' for target in node.targets):
                return ast.literal_eval(node.value)
    raise ValueError(f'Unable to read the Gandalf layout declaration: {path}')
