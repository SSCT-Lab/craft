"""Fetch a pinned public Sentence-BERT checkpoint, never calls an LLM API."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'config' / 'sbert_checkpoint.json'


def matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry['bytes']:
        return False
    fingerprint = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            fingerprint.update(chunk)
    return fingerprint.hexdigest() == entry['sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    lock = json.loads(CHECKPOINT.read_text(encoding='utf-8'))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    revision = lock['revision']
    for entry in lock['files']:
        name = entry['path']
        target = out / name
        if matches(target, entry):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{lock['repository']}/resolve/{revision}/{name}?download=true"
        temporary = target.with_suffix(target.suffix + '.part')
        try:
            with urllib.request.urlopen(url, timeout=55) as response, temporary.open('wb') as destination:
                shutil.copyfileobj(response, destination)
            if not matches(temporary, entry):
                raise ValueError(f'Checkpoint checksum mismatch: {name}')
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f'Downloaded and verified {name}', flush=True)
    (out / 'download_manifest.json').write_bytes(CHECKPOINT.read_bytes())
    print(f'Verified pinned revision {revision}')

if __name__ == '__main__':
    main()
