"""Record one method's outcomes on a batch of frozen source cases."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import worker_lock

from ..code.common import digest, read, sha, write
from ..code.run_experiment import Campaign
from .intent_review import freeze
from .model_relay import utc_now
from .run_batches import terminal_path


def run_batch(campaign, method, batch, sources, totals, execute, *, workers=4):
    report_path = campaign.root / 'batches' / f'batch_{batch:04d}.json'
    errors = []
    ids = [source['case_id'] for source in sources]

    def save():
        cases = []
        for source in sources:
            cid = source['case_id']
            path = terminal_path(campaign, method, cid)
            if not path.is_file():
                continue
            row = read(path)
            if (row['case_id'] != cid or row['method'] != method
                    or row['source_sha256'] != source['frozen_case_sha256']):
                raise ValueError(f'The terminal differs from the frozen source: {method} {cid}.')
            cases.append({'case_id': cid, 'source_api': row['source_api'], 'status': row['status'],
                          'S': row['executable'], 'terminal_sha256': sha(path), 'terminal': str(path)})
        counts = {'completed': len(cases), 'S': sum(row['S'] for row in cases)}
        group = {**counts, 'statuses': dict(Counter(row['status'] for row in cases)), 'cases': cases}
        report = {'batch': batch, 'N': len(ids), 'source_case_ids': ids, 'complete': len(cases) == len(ids),
                  'methods': {method: group}, 'errors': errors, 'updated_utc': utc_now()}
        write(report_path, report)
        write(campaign.root / 'progress.json', {'phase': 'migration_batch', 'batch': batch,
              'N': totals['N'], 'methods': {method: {k: totals[k] + count for k, count in counts.items()}},
              'batch_complete': report['complete'], 'errors': errors, 'updated_utc': utc_now()})
        return report

    report = save()
    if report['complete']:
        return report
    pending = [source for source in sources if not terminal_path(campaign, method, source['case_id']).is_file()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {pool.submit(execute, source): source for source in pending}
        for future in as_completed(active):
            source = active[future]
            try:
                future.result()
            except Exception as exc:
                error = {'method': method, 'case_id': source['case_id'], 'source_api': source['source_api'],
                         'error_type': type(exc).__name__, 'detail': str(exc)[:1400]}
                errors.append(error)
                print(error, flush=True)
            report = save()
    return report


def shared_local_sources(campaign):
    config = campaign.verify_environment()
    cohort = read(campaign.root / 'cohort_reference.json')
    sources = campaign.prepared()
    ids = [source['case_id'] for source in sources]
    reference = Campaign(cohort['reference_run'])
    mongo = cohort['freefuzz_mongodb_snapshot']
    if (config['kind'] != 'experiment' or config['cases_per_api'] != 3 or config['picks'] is not None
            or campaign.protocol != reference.protocol or not mongo['matches_snapshot']
            or mongo['snapshot_sha256'] != config['source_snapshot_sha256']):
        raise ValueError('The run does not match the prepared source and runtime protocol.')
    if (cohort['N'] != len(ids) or cohort['ordered_case_ids_sha256'] != digest(ids)
            or cohort['source_cases_sha256'] != sha(campaign.root / 'data' / 'source_cases.json')
            or cohort['prepared_sha256'] != sha(campaign.root / 'data' / 'prepared.json')
            or sources != reference.prepared()):
        raise ValueError('The run has a different frozen source cohort.')
    for name, hashes in cohort['baseline_runs'].items():
        baseline = Campaign(name)
        if (sha(baseline.root / 'final_comparison.json') != hashes['comparison_sha256']
                or sha(baseline.root / 'final_verification.json') != hashes['verification_sha256']):
            raise ValueError(f'Reference results changed for {name}.')
    return sources


def run_local_batches(campaign, method, sources, execute, method_plan):
    size = campaign.protocol['batch_size']
    methods = (method,)
    with worker_lock(campaign.root / 'batch_runner'):
        (campaign.method_root(method) / 'tasks').mkdir(parents=True, exist_ok=True)
        prepared = read(campaign.root / 'data' / 'prepared.json')
        freeze(campaign.root / 'batch_plan.json', {
            'methods': list(methods), 'batch_size': size, 'source_N': len(sources),
            'source_candidates': prepared['source_count'], 'source_order': [s['case_id'] for s in sources],
            'source_manifest_sha256': prepared['source_cases_sha256'], **method_plan,
        })
        totals = {'N': len(sources), 'completed': 0, 'S': 0}
        for offset in range(0, len(sources), size):
            batch = offset // size + 1
            report = run_batch(campaign, method, batch, sources[offset:offset + size], totals, execute)
            if not report['complete']:
                write(campaign.root / 'progress.json', {'phase': 'batch_incomplete', 'batch': batch,
                      'N': len(sources), 'errors': report['errors'], 'updated_utc': utc_now()})
                raise RuntimeError(f'Batch {batch} has pending attempts. Completed terminals were retained.')
            group = report['methods'][method]
            totals['completed'] += group['completed']
            totals['S'] += group['S']
            print(f"Batch {batch} saved. S={group['S']} of {report['N']}.", flush=True)
        metrics = campaign.summarize(sources, methods)
        write(campaign.root / 'progress.json', {'phase': 'execution_complete', 'N': len(sources),
              'batches': batch, 'methods': metrics, 'updated_utc': utc_now()})
        print(metrics, flush=True)


