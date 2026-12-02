"""Small auditable utilities shared by the experiment drivers."""
from __future__ import annotations
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def sanitized(value):
    if isinstance(value, dict):
        return {k: ('[REDACTED]' if re.search(r'api.?key|authorization|password|secret', k, re.I)
                    and k not in ('key_environment',) else sanitized(v)) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [sanitized(v) for v in value]
    if isinstance(value, str):
        return re.sub(r'sk-[A-Za-z0-9_-]{16,}', '[REDACTED]', value)
    return value

def protocol():
    return read_json(ROOT / 'configs/protocol.json')
