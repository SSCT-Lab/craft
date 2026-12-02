"""Run CRAFT and CrossProbe Flash on identical, ordered batches of eligible PT→TF cases."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
import time

from experiments.craft_vs_crossprobe.pytorch2tensorflow.code import crossprobe
from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import worker_lock

from ..code.common import digest, read, sha, write
from ..code.prepare_data import inventory
from ..code.run_experiment import Campaign
from .model_relay import ModelRequestError, RelayClient, utc_now

METHODS = ('craft', 'crossprobe_flash')


def terminal_path(campaign, method, case_id):
    return campaign.method_root(method) / 'tasks' / case_id / 'terminal.json'


class FlashDecisions:
    def __init__(self, campaign, docs, client):
        self.directory = campaign.method_root('crossprobe_flash') / 'matching'
        self.protocol = campaign.protocol
        self.docs = docs
        self.docs_sha256 = sha(campaign.docs_path)
        self.client = client
        self.locks = defaultdict(Lock)

    def get(self, api):
        stem = digest(api)[:16]
        decision = self.directory / 'decisions' / f'{stem}.json'
        with self.locks[api]:
            if not decision.is_file():
                result = crossprobe.flash_match(api, self.docs, self.protocol, self.client,
                                                self.directory / 'requests' / f'{stem}.json')
                write(decision, {'source_api': api, 'documentation_sha256': self.docs_sha256, 'decision': result})
            saved = read(decision)
            if saved['source_api'] != api or saved['documentation_sha256'] != self.docs_sha256:
                raise ValueError(f'Flash decision changed for {api}.')
            return saved['decision']

    def publish(self, sources):
        mapping = {api: self.get(api) for api in sorted({source['source_api'] for source in sources})}
        write(self.directory / 'mapping.json', {'mapping': mapping, 'documentation_sha256': self.docs_sha256,
                                                'model': self.protocol['flash_matching_model']})


def batch_report(campaign, number, sources, errors):
    methods = {}
    for method in METHODS:
        cases = []
        for source in sources:
            case_id = source['case_id']
            path = terminal_path(campaign, method, case_id)
            if not path.is_file():
                continue
            result = read(path)
            if result['source_sha256'] != source['frozen_case_sha256']:
                raise ValueError(f'Frozen source differs in terminal for {method} {case_id}.')
            cases.append({'case_id': case_id, 'source_api': result['source_api'], 'status': result['status'],
                          'S': result['executable'], 'terminal_sha256': sha(path), 'terminal': str(path)})
        methods[method] = {'completed': len(cases), 'S': sum(case['S'] for case in cases),
                           'statuses': dict(Counter(case['status'] for case in cases)), 'cases': cases}
    return {'batch': number, 'N': len(sources), 'source_case_ids': [source['case_id'] for source in sources],
            'complete': all(method['completed'] == len(sources) for method in methods.values()),
            'methods': methods, 'errors': errors, 'updated_utc': utc_now()}


def run_batch(campaign, number, sources, completed, flash, craft, docs, client, source_progress):
    batch_path = campaign.root / 'batches' / f'batch_{number:04d}.json'
    errors = []

    def save(latest=None):
        report = batch_report(campaign, number, sources, errors)
        write(batch_path, report)
        totals = {method: {k: completed[method][k] + report['methods'][method][k] for k in ('completed', 'S')}
                  for method in METHODS}
        write(campaign.root / 'progress.json', {'phase': 'migration_batch', 'batch': number,
                                               **source_progress(), 'methods': totals, 'latest': latest,
                                               'batch_complete': report['complete'], 'updated_utc': utc_now()})
        return report

    def execute(method, source):
        for attempt in range(3):
            try:
                if method == 'craft':
                    mapping, method_docs = craft
                else:
                    api = source['source_api']
                    mapping, method_docs = {api: flash.get(api)}, docs
                return campaign.run_case(method, source, mapping, method_docs, client)
            except ModelRequestError as exc:
                if not exc.retryable or attempt == 2:
                    raise
                time.sleep(15 * (attempt + 1))

    report = save()
    if not report['complete']:
        with ThreadPoolExecutor(max_workers=4) as pool:
            active = {pool.submit(execute, method, source): (method, source)
                      for source in sources for method in METHODS
                      if not terminal_path(campaign, method, source['case_id']).is_file()}
            for future in as_completed(active):
                method, source = active[future]
                latest = {'method': method, 'case_id': source['case_id'], 'source_api': source['source_api']}
                try:
                    result = future.result()
                    latest.update(status=result['status'], S=result['executable'])
                except Exception as exc:
                    latest.update(status='incomplete', error_type=type(exc).__name__, detail=str(exc)[:1400])
                    errors.append(latest)
                    print(latest, flush=True)
                report = save(latest)
    return report


def run(name, max_batches):
    campaign = Campaign(name)
    config = campaign.verify_environment()
    if config['kind'] != 'experiment' or config['picks'] is not None:
        raise ValueError('The two-method runner expects a formal campaign inventory.')
    mongo = read(campaign.root / 'mongo_preflight.json')
    if not mongo['matches_snapshot'] or mongo['snapshot_sha256'] != config['source_snapshot_sha256']:
        raise ValueError('The preflight database does not match the campaign input.')
    rows = list(inventory(config['cases_per_api'], seed=campaign.protocol['seed']))
    batch_size = campaign.protocol['batch_size']

    with worker_lock(campaign.root / 'batch_runner'):
        # The complete raw API inventory fixes the documentation before any method sees a case.
        if not campaign.docs_path.is_file():
            write(campaign.docs_path, crossprobe.prepare_docs({row['source_api'] for row in rows}))
        docs = read(campaign.docs_path)['apis']
        craft = campaign.craft_inputs()
        plan = {'methods': list(METHODS), 'batch_size': batch_size, 'source_candidates': len(rows),
                'source_snapshot_sha256': config['source_snapshot_sha256'],
                'documentation_sha256': sha(campaign.docs_path), 'runner_sha256': sha(Path(__file__)),
                'source_order': [row['case_id'] for row in rows]}
        plan_path = campaign.root / 'batch_plan.json'
        if plan_path.is_file() and read(plan_path) != plan:
            raise ValueError('Batch plan differs from the existing run.')
        if not plan_path.is_file():
            write(plan_path, plan)

        cursor, offset, number = 0, 0, 1
        sources = []
        totals = {method: {'completed': 0, 'S': 0} for method in METHODS}
        statuses = Counter()
        prepared = campaign.root / 'data' / 'prepared.json'
        newly_completed = 0

        def source_progress():
            nonlocal cursor
            while cursor < len(rows):
                case_id = rows[cursor]['case_id']
                path = campaign.root / 'sources' / case_id / 'terminal.json'
                if not path.is_file():
                    break
                record = read(path)
                if record['case_id'] != case_id:
                    raise ValueError('Source terminal ID differs from the frozen inventory.')
                statuses[record['source_status']] += 1
                if record['source_status'] == 'eligible':
                    sources.append(record)
                cursor += 1
            return {'source_candidates_total': len(rows), 'source_candidates_processed': cursor,
                    'source_statuses': dict(statuses), 'eligible_so_far': len(sources),
                    'final_N': len(sources) if prepared.is_file() and cursor == len(rows) else None}

        print(f'{len(rows)} source candidates. Processing common batches of {batch_size}.', flush=True)
        while True:
            snapshot = source_progress()
            all_ready = snapshot['final_N'] is not None
            if all_ready and campaign.prepared() != sources:
                raise ValueError('Streamed source IDs or evidence differ from the final frozen cohort.')
            next_cases = sources[offset:offset + batch_size]
            if len(next_cases) == batch_size or (all_ready and next_cases):
                client = RelayClient(name, campaign.protocol, number)
                flash = FlashDecisions(campaign, docs, client)
                prior = batch_report(campaign, number, next_cases, [])
                report = run_batch(campaign, number, next_cases, totals, flash, craft, docs, client, source_progress)
                counts = ', '.join(f'{method} {result["completed"]}/{len(next_cases)}'
                                   for method, result in report['methods'].items())
                print(f'Batch {number} saved ({counts})', flush=True)
                if prepared.is_file():
                    campaign.summarize(campaign.prepared(), METHODS)
                if not report['complete']:
                    write(campaign.root / 'progress.json', {'phase': 'batch_incomplete', 'batch': number,
                                                           **source_progress(), 'errors': report['errors'],
                                                           'updated_utc': utc_now()})
                    raise RuntimeError(f'Batch {number} has pending attempts. Completed terminals were retained.')
                for method in METHODS:
                    for field in ('completed', 'S'):
                        totals[method][field] += report['methods'][method][field]
                offset += len(next_cases)
                number += 1
                newly_completed += not prior['complete']
                if max_batches is not None and newly_completed >= max_batches and (not all_ready or offset < len(sources)):
                    write(campaign.root / 'progress.json', {'phase': 'batch_complete', 'batches': number - 1,
                                                           **source_progress(), 'methods': totals,
                                                           'updated_utc': utc_now()})
                    return
            elif all_ready:
                if not sources:
                    raise ValueError('The frozen cohort contains no eligible source cases.')
                flash = FlashDecisions(campaign, docs, RelayClient(name, campaign.protocol, number))
                flash.publish(sources)
                metrics = campaign.summarize(sources, METHODS)
                write(campaign.root / 'progress.json', {'phase': 'execution_complete', 'batches': number - 1,
                                                       **snapshot, 'methods': metrics, 'updated_utc': utc_now()})
                print(metrics, flush=True)
                return
            else:
                write(campaign.root / 'progress.json', {'phase': 'waiting_for_sources', 'next_batch': number,
                                                       **snapshot, 'methods': totals, 'updated_utc': utc_now()})
                time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--max-batches', type=int, default=1)
    args = parser.parse_args()
    if args.max_batches < 1:
        parser.error('--max-batches must be positive.')
    run(args.run_name, args.max_batches)
