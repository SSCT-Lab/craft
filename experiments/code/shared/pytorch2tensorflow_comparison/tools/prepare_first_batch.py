"""Save the first common batch, its Flash prompts, and local CRAFT candidates."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.craft_vs_crossprobe.pytorch2tensorflow.code import craft_adapter, crossprobe

from ..code.common import read, sha, write
from ..code.execution import diagnostic, execute
from ..code.prepare_data import inventory
from ..code.run_experiment import Campaign, next_attempt
from .model_relay import utc_now
from .run_batches import batch_report


class Drafted(Exception):
    pass


class DraftOnly:
    def ask(self, model, messages, path):
        write(path, {'state': 'local_draft', 'model': model, 'messages': messages})
        raise Drafted


def first_batch(campaign, count, rows):
    selected = []
    for row in rows:
        path = campaign.root / 'sources' / row['case_id'] / 'terminal.json'
        if not path.is_file():
            break
        result = read(path)
        if result['source_status'] == 'eligible':
            campaign.fixture(result)
            selected.append(result)
            if len(selected) == count:
                return selected
    raise RuntimeError(f'{len(selected)} eligible prefix cases are ready, fewer than {count}.')


def native_candidate(campaign, source, mapping, docs):
    case, fixture, source_directory = campaign.fixture(source)
    api = case['source_api']
    target = mapping.get(api)
    if not target:
        result = campaign.run_case('craft', source, mapping, docs)
        return {'state': 'final_unmapped', 'case_id': result['case_id'], 'source_api': api}
    folder = campaign.method_root('craft') / 'local_native_candidates' / case['case_id']
    record = folder / 'candidate.json'
    if record.is_file():
        saved = read(record)
        if saved['source_sha256'] != source['frozen_case_sha256']:
            raise ValueError(f'Native candidate source changed for {case["case_id"]}.')
        return saved
    result = {'case_id': case['case_id'], 'source_api': api, 'target_api': target,
              'source_sha256': source['frozen_case_sha256']}
    try:
        body = craft_adapter.native_code(case, target, docs)
    except (ValueError, KeyError, TypeError) as exc:
        result.update(state='needs_model_generation', reason=str(exc))
    else:
        destination = next_attempt(folder) / 'native'
        execution = execute('tf', case, fixture, destination,
                            campaign.protocol['execution_timeout_seconds'], body=body)
        compare = diagnostic(source_directory, destination, campaign.protocol)
        result.update(state='initial_target_executed' if execution['executable'] else 'initial_target_failed',
                      execution=execution, numeric_diagnostic=compare)
    write(record, result)
    return result


def prepare(campaign):
    config = campaign.verify_environment()
    mongo = read(campaign.root / 'mongo_preflight.json')
    if not mongo['matches_snapshot'] or mongo['snapshot_sha256'] != config['source_snapshot_sha256']:
        raise ValueError('Database fingerprint differs from the run input.')
    rows = list(inventory(config['cases_per_api'], seed=campaign.protocol['seed']))
    sources = first_batch(campaign, campaign.protocol['batch_size'], rows)
    if not campaign.docs_path.is_file():
        write(campaign.docs_path, crossprobe.prepare_docs({row['source_api'] for row in rows}))
    docs = read(campaign.docs_path)['apis']
    draft_dir = campaign.method_root('crossprobe_flash') / 'matching' / 'first_batch_drafts'
    draft_dir.mkdir(parents=True, exist_ok=True)
    source_apis = sorted({source['source_api'] for source in sources})
    flash = []
    for api in source_apis:
        match = draft_dir / f'{api}.json'
        try:
            decision = crossprobe.flash_match(api, docs, campaign.protocol, DraftOnly(), match)
            flash.append({'source_api': api, 'local_screen': decision})
        except Drafted:
            flash.append({'source_api': api, 'draft': str(match), 'sha256': sha(match)})
    write(campaign.root / 'first_batch_inputs.json', {
        'N': len(sources), 'source_case_ids': [source['case_id'] for source in sources],
        'documentation_sha256': sha(campaign.docs_path), 'flash': flash,
        'drafts_created_utc': utc_now(),
    })
    mapping, craft_docs = campaign.craft_inputs()
    local_report = campaign.root / 'first_batch_local.json'
    cases = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(lambda source: native_candidate(campaign, source, mapping, craft_docs), sources):
            cases.append(result)
            write(local_report, {'N': len(sources), 'local_cases_completed': len(cases),
                                 'craft_local_states': dict(Counter(case['state'] for case in cases)),
                                 'flash_drafts': sum('draft' in row for row in flash), 'updated_utc': utc_now()})
    write(campaign.root / 'batches' / 'batch_0001.json', batch_report(campaign, 1, sources, []))
    print(read(local_report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    prepare(Campaign(parser.parse_args().run_name))
