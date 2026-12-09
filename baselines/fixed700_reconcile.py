"""Close an observed transport interruption without repeating a possibly billed call.

This is an operational reconciliation outside the frozen generator. It retains
the original dispatched request, source, prior responses and successful target.
Only use after the worker has exited and the transport error or user interruption
has been recorded. Never infer a returned response from an interrupted request.
"""
import argparse
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, json_digest, load, worker_lock
from experiments.code.shared.intent import build_audit_record
from .fixed700 import source_case


def reconcile(run, case_id, evidence, failure_kind='read_timeout'):
    if failure_kind not in {'read_timeout', 'worker_tls_eof', 'user_interruption'}:
        raise ValueError('Unrecognized observed transport interruption')
    folder = run / 'cases' / case_id
    if folder.parent != run / 'cases' or not folder.is_dir():
        raise ValueError('Unknown case directory')
    if (folder / 'terminal.json').exists():
        raise ValueError('Already terminal; never replace outcomes')
    manifest = load(run / 'campaign.json')
    if case_id not in manifest['source_case_ids']:
        raise ValueError('Not in frozen cohort')
    requests = sorted(folder.glob('attempt_*/request.json'))
    unresolved = [p for p in requests if load(p)['status'] == 'dispatched']
    if len(unresolved) != 1:
        raise ValueError('Need exactly one unreplied request; HTTP errors require separate diagnosis')
    attempts = [load(p) for p in sorted(folder.glob('attempt_*/result.json'))]
    successes = [a for a in attempts if a['execution']['executable']]
    selected = (next((a for a in successes if a['numeric_diagnostic'].get('agrees') is True), successes[-1])
                if successes else attempts[-1] if attempts else None)
    execution = dict(selected['execution']) if selected else {
        'executable': False,
        'status': ('generation_transport_timeout' if failure_kind == 'read_timeout' else
                   'generation_interrupted' if failure_kind == 'user_interruption' else 'generation_transport_error')}
    if selected and execution['executable']:
        execution['target_code_path'] = str(folder / f'attempt_{selected["attempt"]}/target/target.py')
    case = source_case({}, run / 'fixtures' / case_id)
    method = manifest['method']
    note = {'kind': 'observed_' + failure_kind + '_no_replay', 'evidence': evidence,
            'unreplied_request': str(unresolved[0]), 'request_sha256': digest(unresolved[0]),
            'usage_unknown': True, 'request_repeated': False,
            'no_prompt_or_response_or_completed_outcome_modified': True}
    if failure_kind == 'worker_tls_eof':
        note['per_request_exception'] = 'unknown; worker logged TLS EOF, other concurrent sends also have no recorded response'
    if failure_kind == 'user_interruption':
        note['per_request_exception'] = 'unknown; user interrupted the campaign before a response was recorded'
    atomic_json(folder / 'transport_reconciliation.json', note)
    record = {'case_id': case_id, 'source_api': case['source_api'], 'method': method,
              'campaign_sha256': json_digest(manifest), 'terminal': True, 'status': execution['status'],
              'target_api': None, 'S_first': int(bool(attempts and attempts[0]['execution']['executable'])),
              'S': int(execution['executable']), 'P': None if execution['executable'] else 0,
              'generation_attempts': len(requests), 'selected_attempt': selected['attempt'] if selected else None,
              'numeric_agrees': selected['numeric_diagnostic'].get('agrees') if selected else None,
              'audit': build_audit_record(case, method, execution), 'transport_usage_unknown': True,
              'evidence_sha256': {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob('*') if p.is_file()}}
    atomic_json(folder / 'terminal.json', record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--case-id', required=True)
    p.add_argument('--evidence', required=True)
    p.add_argument('--failure-kind', choices=['read_timeout', 'worker_tls_eof', 'user_interruption'], default='read_timeout')
    args = p.parse_args()
    with worker_lock(args.run):
        reconcile(args.run.resolve(), args.case_id, args.evidence, args.failure_kind)
    print('Closed observed transport interruption without repeating the request.')


if __name__ == '__main__': main()
