"""Continue final-protocol Qwen reviews in durable batches of at most 50."""
from pathlib import Path
import os
import subprocess
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / 'code'))
from checkpoint_store import atomic_json, digest, load, utc_now, worker_lock


def completed():
    return {p.parent.name for p in (OUT / 'intent_reviews_final').glob('*/finalized.json')}


def main():
    protocol = load(OUT / 'full_review_protocol_final.json')
    assert digest(OUT / 'audit_full_final.py') == protocol['audit_script_sha256']
    ids = [e['case_id'] for e in load(OUT / 'review_packet_manifest_v4.json')['cases']]
    folder = OUT / 'intent_batches_final'
    with worker_lock(OUT / 'intent_batch_coordinator_final'):
        number = max([int(p.stem.split('_')[1]) for p in folder.glob('batch_*.json')] or [0])
        while set(ids) - completed():
            number += 1; before = completed()
            selected = [cid for cid in ids if cid not in before][:50]
            path = folder / f'batch_{number:03d}.json'
            summary = {'batch': number, 'started_utc': utc_now(), 'case_ids': selected,
                       'N': len(selected), 'state': 'running', 'CRAFT_executed': False}
            atomic_json(path, summary)
            with (folder / f'batch_{number:03d}.log').open('a', encoding='utf-8') as log:
                workers = 8 if load(OUT / 'intent_review_progress.json').get('review_complete') else 4
                command = [sys.executable, '-B', '-X', 'utf8', str(OUT / 'audit_full_final.py'),
                           'review', '--workers', str(workers), '--max-cases', '50']
                child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding='utf-8', errors='replace')
                atomic_json(folder / f'batch_{number:03d}_worker.json', {'pid': child.pid, 'command': command})
                for line in child.stdout:
                    log.write(line); log.flush(); os.fsync(log.fileno())
                    print(line, end='', flush=True)
                returncode = child.wait()
            after = completed()
            summary.update(completed_utc=utc_now(), returncode=returncode,
                           newly_completed_case_ids=[cid for cid in ids if cid in after - before],
                           total_new_cases_reviewed=len(after),
                           state='completed' if returncode == 0 else 'interrupted')
            atomic_json(path, summary)
            print(f'Intent batch {number}: {len(after)}/245 new runnable cases reviewed', flush=True)
            if returncode != 0:
                raise SystemExit(returncode)
            assert set(selected).issubset(after), 'Review batch did not commit its planned cases'
        print('All final-protocol intent reviews completed; pilot reviews reused.', flush=True)


if __name__ == '__main__':
    main()
