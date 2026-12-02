"""Fetch and verify the precise upstream source subset used by the experiment."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

from prepare_runtime_copy import initial_patch, SOURCE, WORK, EXPERIMENT, PATCHES


def read_record(root, row):
    relative = PurePosixPath(row['path'])
    if relative.is_absolute() or '..' in relative.parts or '\\' in str(relative) or ':' in str(relative):
        raise ValueError(f'Invalid locked path: {relative}')
    return root.joinpath(*relative.parts)


def validate(data, row):
    blob = b'blob ' + str(len(data)).encode('ascii') + b'\0' + data
    if (len(data) != row['bytes'] or hashlib.sha1(blob).hexdigest() != row['git_blob_sha1']
            or hashlib.sha256(data).hexdigest() != row['sha256']):
        raise ValueError(f'Upstream bytes differ from the lock: {row["path"]}')


def fetch(local_source: Path | None):
    lock = json.loads((EXPERIMENT / 'references/gandalf-master-source-lock.json').read_text('utf-8'))
    working = json.loads((PATCHES / 'manifest.json').read_text('utf-8'))
    expected = working['all_working_file_hashes']
    if (lock['commit'] != working['upstream_commit'] or len(lock['files']) != lock['file_count']
            or {row['path'] for row in lock['files']} != set(expected)):
        raise ValueError('The upstream and working locks disagree')

    def retrieve(row):
        dst = read_record(SOURCE, row)
        if dst.is_file():
            data = dst.read_bytes()
        elif local_source is not None:
            data = read_record(local_source, row).read_bytes()
        else:
            url = ('https://raw.githubusercontent.com/Gandalf401/Gandalf/'
                   + lock['commit'] + '/' + quote(row['path']))
            request = Request(url, headers={'User-Agent': 'CRAFT-reproduction'})
            with urlopen(request, timeout=45) as response:
                data = response.read(row['bytes'] + 1)
        validate(data, row)
        return dst, data

    with ThreadPoolExecutor(max_workers=8) as workers:
        for raw, data in workers.map(retrieve, lock['files']):
            if not raw.exists():
                raw.parent.mkdir(parents=True, exist_ok=True)
                tmp = raw.with_name(raw.name + '.downloading')
                tmp.write_bytes(data)
                tmp.replace(raw)
            name = raw.relative_to(SOURCE).as_posix()
            target = read_record(WORK, {'path': name})
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            working_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            if working_hash != expected[name] and target.suffix == '.py' and target.read_bytes() == data:
                initial_patch(target)
                working_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            if working_hash != expected[name]:
                raise ValueError(f'Compatibility bytes differ from the working lock: {name}')

    print(f'Verified {len(expected)} original and working files at {lock["commit"]}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-source', type=Path, help='read from an existing upstream checkout or snapshot')
    args = parser.parse_args()
    fetch(args.local_source)


if __name__ == '__main__':
    main()
