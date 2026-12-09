"""Package completed runs with portable, independently verifiable receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from experiments.code.shared.checkpoints import atomic_json, digest, load


def verify(archive, manifest):
    expected = load(manifest)
    if digest(archive) != expected['archive_sha256']:
        raise ValueError('Changed evidence archive')
    seen = set()
    with tarfile.open(archive, 'r:gz') as handle:
        for member in handle:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts or member.name in seen:
                raise ValueError('Unsafe or duplicate evidence member')
            record = expected['files'].get(member.name)
            if record is None or member.size != record['bytes']:
                raise ValueError('Unexpected evidence member')
            stream = handle.extractfile(member)
            sha = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                sha.update(chunk)
            if sha.hexdigest() != record['sha256']:
                raise ValueError('Evidence member digest mismatch')
            seen.add(member.name)
    if seen != set(expected['files']):
        raise ValueError('Missing evidence members')
    return {'verified_files': len(seen), 'archive_sha256': expected['archive_sha256']}


def pack(run, output, extra_logs=()):
    summary = load(run / 'summary.json')
    if summary.get('N') != 805 or summary.get('completed') != 805:
        raise ValueError('Only completed 805-case campaigns can be packaged')
    files = {}
    allowed = {'.json', '.jsonl', '.csv', '.txt', '.log', '.py', '.npz'}
    for path in sorted(run.rglob('*')):
        relative = path.relative_to(run)
        if not path.is_file() or set(relative.parts) & {'fixtures', 'session', '__pycache__'} or path.suffix == '.lock':
            continue
        if path.is_symlink() or path.suffix not in allowed:
            raise ValueError('Unexpected artifact; inspect before packaging: ' + str(relative))
        files['run/' + relative.as_posix()] = path
    for path in extra_logs:
        if path.suffix != '.log' or not path.is_file():
            raise ValueError('Only observed external worker logs are accepted')
        name = 'external_logs/' + path.name
        if name in files:
            raise ValueError('Duplicate external log name')
        files[name] = path
    output.mkdir(parents=True, exist_ok=True)
    archive = output / 'evidence.tar.gz'
    temporary = output / '.evidence.tar.gz.tmp'
    receipts = {}
    with tarfile.open(temporary, 'w:gz', compresslevel=6) as handle:
        for name, path in files.items():
            sha = digest(path)
            receipts[name] = {'sha256': sha, 'bytes': path.stat().st_size, 'original_path': str(path)}
            info = handle.gettarinfo(str(path), arcname=name)
            info.uid = info.gid = 0
            info.uname = info.gname = ''
            info.mtime = 0
            with path.open('rb') as source:
                handle.addfile(info, source)
            if digest(path) != sha:
                raise ValueError('Evidence changed during packaging')
    temporary.replace(archive)
    manifest = output / 'evidence_manifest.json'
    atomic_json(manifest, {'archive_sha256': digest(archive), 'original_run_directory': str(run),
                          'files': receipts, 'request_response_and_outputs_unmodified': True,
                          'source_fixtures': 'experiments/data/tensorflow; omitted duplicates are reconstructed from the published fixture index',
                          'path_mapping': 'Original absolute paths are retained as evidence. Map each original_path to its archive member; do not execute archived commands blindly.'})
    proof = verify(archive, manifest)
    atomic_json(output / 'evidence_verification.json', proof)
    return {**proof, 'archive_bytes': archive.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('pack')
    create.add_argument('--run', type=Path, required=True)
    create.add_argument('--output', type=Path, required=True)
    create.add_argument('--extra-log', type=Path, action='append', default=[])
    check = sub.add_parser('verify')
    check.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    result = (pack(args.run.resolve(), output, [p.resolve() for p in args.extra_log]) if args.command == 'pack'
              else verify(output / 'evidence.tar.gz', output / 'evidence_manifest.json'))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
