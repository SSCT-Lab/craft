"""Archive complete semantic reviews and every explicitly referenced evidence file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tarfile

from experiments.code.shared.checkpoints import atomic_json, digest
from .fixed700 import ROOT
from .fixed700_evidence import verify
from .fixed700_review_finalize import collect


def referenced_files(value):
    """Include original and corrected judgments without resolving their labels."""
    found = set()
    if isinstance(value, dict):
        found.update(Path(p) for p in value.get('evidence_paths', []))
        for name, expected in value.get('additional_evidence_sha256', {}).items():
            path = Path(name)
            if digest(path) != expected:
                raise ValueError('Changed adjudication evidence: ' + name)
            found.add(path)
        for child in value.values(): found.update(referenced_files(child))
    elif isinstance(value, list):
        for child in value: found.update(referenced_files(child))
    return found


def pack(directory, secret_files=()):
    entries, finalized, progress = collect(directory)
    if progress['unresolved']:
        raise ValueError('Only completed independent reviews can be packaged')
    selected = referenced_files(finalized)
    for entry in entries:
        material = Path(entry['material_path'])
        selected.add(material)
        selected.update(referenced_files(json.loads(material.read_text())))
    selected.update(p for p in directory.glob('*.json*') if p.is_file())
    selected.update(p for p in directory.glob('*.md') if p.is_file())
    selected.update(p for p in (directory / 'adjudication_evidence').rglob('*') if p.is_file())
    selected.update(ROOT / name for name in [
        'baselines/fixed700_review_materials.py', 'baselines/fixed700_review_finalize.py',
        'baselines/fixed700_review_evidence.py', 'experiments/code/shared/intent.py'])
    # Credentials are inspected only in memory; neither values nor credential files
    # enter the archive or the receipt. This is a content check, not redaction.
    secrets = [p.read_bytes().strip() for p in secret_files]
    secrets = [value for value in secrets if value]
    files = {}
    for path in sorted(selected):
        if not path.is_file() or path.is_symlink() or path.suffix in {'.key', '.env', '.pyc'}:
            raise ValueError('Unexpected review evidence path: ' + str(path))
        payload = path.read_bytes()
        if any(value in payload for value in secrets) or re.search(rb'\bsk-[A-Za-z0-9_-]{20,}', payload):
            raise ValueError('Possible credential in review evidence: ' + str(path))
        try:
            name = 'workspace/' + path.relative_to(ROOT).as_posix()
        except ValueError:
            name = 'external/' + digest(path) + '/' + path.name
        if name in files: raise ValueError('Duplicate archived review evidence')
        files[name] = path
    output = directory / 'evidence_bundle'
    output.mkdir(exist_ok=True)
    archive = output / 'evidence.tar.gz'
    temporary = output / '.evidence.tar.gz.tmp'
    receipts = {}
    with tarfile.open(temporary, 'w:gz', compresslevel=6) as handle:
        for name, path in files.items():
            sha = digest(path)
            receipts[name] = {'sha256': sha, 'bytes': path.stat().st_size, 'original_path': str(path)}
            info = handle.gettarinfo(str(path), arcname=name)
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ''
            with path.open('rb') as source: handle.addfile(info, source)
            if digest(path) != sha: raise ValueError('Review evidence changed while packaging')
    temporary.replace(archive)
    manifest = output / 'evidence_manifest.json'
    atomic_json(manifest, {'archive_sha256': digest(archive), 'files': receipts,
                          'distinct_programs': len(entries), 'reviewer_kind': 'independent_agent',
                          'all_explicit_review_evidence_included': True,
                          'credential_content_check_passed': True,
                          'path_mapping': 'Map original_path to its archive member. Paths in original reviews stay unchanged.',
                          'review_provenance': progress})
    result = verify(archive, manifest)
    atomic_json(output / 'evidence_verification.json', result)
    return {**result, 'archive_bytes': archive.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'baselines/reports/fixed700/intent_reviews')
    parser.add_argument('--secret-file', type=Path, action='append', default=[])
    args = parser.parse_args()
    print(json.dumps(pack(args.directory.resolve(), args.secret_file)))


if __name__ == '__main__': main()
