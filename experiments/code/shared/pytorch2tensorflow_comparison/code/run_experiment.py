"""Prepare, run and summarize the five PT→TF implementations with one shared source cohort."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
from pathlib import Path
import shutil
import sys

from experiments.craft_vs_crossprobe.pytorch2tensorflow.code import craft_adapter, crossprobe
from experiments.craft_vs_crossprobe.tensorflow2pytorch.code.intent import (
    build_audit_record, export_audit_csv, finalize_audits, read_review_csv,
)
from experiments.craft_vs_tensorscope.pytorch2tensorflow.code import tensorscope_adapter
from experiments.craft_vs_xamt.pytorch2tensorflow.code import xamt_adapter
from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import worker_lock

from .common import METHODS, METHOD_ROOT, REPO, ROOT, digest, read, run_name, sha, write
from .execution import execute, run_worker
from .llm import Qwen
from .prepare_data import SNAPSHOT, inventory, materialize

PROTOCOL = ROOT / 'configs' / 'protocol.json'
MAP = REPO / 'component' / 'data' / 'api_mappings_final.csv'
MATCHERS = 'experiments.pytorch2tensorflow_comparison.code.matching_assets'
MODEL_METHODS = ('craft', 'crossprobe_flash', 'crossprobe_bert')


def runtime():
    return {name: importlib.metadata.version(name) for name in ('tensorflow', 'torch', 'numpy', 'pymongo')}


def implementation():
    directories = {ROOT / 'code', *(p / 'code' for p in METHOD_ROOT.values())}
    return {path.relative_to(REPO).as_posix(): sha(path) for directory in sorted(directories)
            for path in sorted(directory.glob('*.py'))}


def next_attempt(folder):
    folder.mkdir(parents=True, exist_ok=True)
    index = max((int(p.name[1:]) for p in folder.glob('a[0-9]*') if p.name[1:].isdigit()), default=0) + 1
    return folder / f'a{index:03d}'


class Campaign:
    def __init__(self, name):
        self.name = run_name(name)
        self.root = (ROOT / 'results' / self.name).resolve()
        self.path = self.root / 'campaign.json'
        self.protocol = read(self.path)['protocol'] if self.path.is_file() else read(PROTOCOL)
        self.protocol['tensorscope_python'] = str((REPO / self.protocol['tensorscope_python']).resolve())

    def method_root(self, method):
        return (METHOD_ROOT[method] / 'results' / self.name / method).resolve()

    @property
    def docs_path(self):
        return self.root / 'data' / 'public_docs.json'

    @property
    def api_path(self):
        return self.root / 'data' / 'source_apis.json'

    def initialize(self, max_cases, picks=None, kind='experiment'):
        self.root.mkdir(parents=True, exist_ok=True)
        config = {'kind': kind, 'direction': 'pytorch2tensorflow', 'cases_per_api': max_cases,
                  'picks': [list(pick) for pick in sorted(picks)] if picks is not None else None,
                  'source_snapshot_sha256': sha(SNAPSHOT), 'legacy_craft_mapping_sha256': sha(MAP),
                  'interpreter': str(Path(sys.executable).resolve()), 'runtime': runtime(),
                  'implementation_sha256': implementation(), 'protocol': self.protocol}
        if self.path.is_file():
            if read(self.path) != config:
                raise ValueError('Existing run uses a different corpus, code, protocol or runtime. Use a fresh run name.')
        else:
            write(self.path, config)
        legacy_mapping = self.root / 'data' / 'craft_mapping.csv'
        legacy_mapping.parent.mkdir(parents=True, exist_ok=True)
        if not legacy_mapping.exists():
            shutil.copyfile(MAP, legacy_mapping)
        if sha(legacy_mapping) != config['legacy_craft_mapping_sha256']:
            raise RuntimeError('CRAFT run mapping fingerprint mismatch.')

    def verify_environment(self):
        config = read(self.path)
        if (config['interpreter'] != str(Path(sys.executable).resolve()) or config['runtime'] != runtime()
                or config['implementation_sha256'] != implementation()
                or config['source_snapshot_sha256'] != sha(SNAPSHOT)):
            raise ValueError('The run is frozen to a different source, implementation or interpreter.')
        return config

    def prepare_source(self, max_cases, picks=None, kind='experiment'):
        self.initialize(max_cases, picks, kind)
        rows = list(inventory(max_cases, picks=picks, seed=self.protocol['seed']))
        if not rows:
            raise ValueError('No source cases selected.')
        dispositions = []
        for i, row in enumerate(rows, 1):
            folder = self.root / 'sources' / row['case_id']
            terminal = folder / 'terminal.json'
            if terminal.is_file():
                record = read(terminal)
                if record['source_status'] == 'eligible':
                    self.fixture(record)
            else:
                attempt = next_attempt(folder)
                fixture = attempt / 'fixture'
                record = {'case_id': row['case_id'], 'source_api': row['source_api'], 'case_index': row['case_index'],
                          'document_id': row['document_id'], 'fixture': str(fixture)}
                try:
                    case = materialize(row, fixture, self.protocol)
                except (ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError,
                        OverflowError, NotImplementedError) as exc:
                    record.update(source_status='fixture_error', error=f'{type(exc).__name__}: {exc}'[:1600])
                else:
                    directory = attempt / 'source'
                    evidence = execute('torch', case, fixture, directory, self.protocol['execution_timeout_seconds'])
                    record.update(source_status='eligible' if evidence['executable'] else 'source_failed',
                                  source_execution=str(directory), error=evidence.get('error'),
                                  frozen_case_sha256=sha(fixture / 'frozen_case.json'))
                write(terminal, record)
            dispositions.append(record)
            if i % self.protocol['batch_size'] == 0:
                print(f'Source preflight {i}/{len(rows)}', flush=True)
        source_apis = sorted({row['source_api'] for row in dispositions if row['source_status'] == 'eligible'})
        write(self.root / 'data' / 'source_cases.json', dispositions)
        write(self.api_path, source_apis)
        if not self.docs_path.is_file():
            write(self.docs_path, crossprobe.prepare_docs(source_apis))
        write(self.root / 'data' / 'prepared.json', {
            'source_cases_sha256': sha(self.root / 'data' / 'source_cases.json'),
            'public_docs_sha256': sha(self.docs_path), 'source_apis_sha256': sha(self.api_path),
            'source_count': len(dispositions), 'eligible_api_count': len(source_apis),
            'source_status_counts': dict(Counter(r['source_status'] for r in dispositions)),
        })
        return dispositions

    def prepared(self):
        stamp = read(self.root / 'data' / 'prepared.json')
        source_index = self.root / 'data' / 'source_cases.json'
        for path, field in [(source_index, 'source_cases_sha256'), (self.docs_path, 'public_docs_sha256'),
                            (self.api_path, 'source_apis_sha256')]:
            if sha(path) != stamp[field]:
                raise RuntimeError(f'Prepared input changed: {path}')
        records = read(source_index)
        if len({row['case_id'] for row in records}) != len(records):
            raise RuntimeError('Source manifest contains duplicate case IDs.')
        return [row for row in records if row['source_status'] == 'eligible']

    def fixture(self, record):
        fixture = Path(record['fixture'])
        meta = fixture / 'frozen_case.json'
        case = read(meta)
        if (record['frozen_case_sha256'] != sha(meta) or record['case_id'] != case['case_id']
                or case['source_sha256'] != sha(fixture / 'source.py') or case['inputs_sha256'] != sha(fixture / 'inputs.npz')):
            raise RuntimeError(f"Frozen fixture changed for {record['case_id']}.")
        return case, fixture, Path(record['source_execution'])

    def prepare_matcher(self, method, client=None, verify_encoder=False):
        directory = self.method_root(method) / 'matching'
        path = directory / 'mapping.json'
        apis = read(self.api_path)
        docs_hash = sha(self.docs_path)
        if not path.is_file():
            if method == 'crossprobe_flash':
                if client is None:
                    raise ValueError('Flash preparation requires the configured model client.')
                docs = read(self.docs_path)['apis']
                decisions = {}
                for api in apis:
                    stem = digest(api)[:16]
                    decisions[api] = crossprobe.flash_match(api, docs, self.protocol, client,
                                                            directory / 'requests' / f'{stem}.json')
                write(path, {'documentation_sha256': docs_hash, 'mapping': decisions,
                             'model': self.protocol['flash_matching_model']})
            else:
                args = [method, self.docs_path, self.api_path, path]
                if verify_encoder:
                    args.append('--verify-encoder')
                result = run_worker(MATCHERS, args, directory, self.protocol['seed'], 1800,
                                    self.protocol['matching_python'])
                if result['exit_code'] or not path.is_file():
                    raise RuntimeError(f'{method} matching preparation failed. See {directory / "stderr.txt"}')
        saved = read(path)
        if saved['documentation_sha256'] != docs_hash or set(saved['mapping']) != set(apis):
            raise ValueError(f'{method} mapping was prepared for a different frozen cohort.')
        return saved['mapping']

    def craft_inputs(self):
        import tensorflow as tf

        mapping_path = self.root / 'data' / 'craft_mapping.csv'
        if sha(mapping_path) != read(self.path)['legacy_craft_mapping_sha256']:
            raise ValueError('The CRAFT mapping changed after the run was initialized.')
        docs = read(self.docs_path)['apis']
        mapping = craft_adapter.read_mapping(mapping_path)
        for name in sorted({target for target in mapping.values() if target and target not in docs}):
            record = crossprobe.runtime_record(tf, name)
            if record:
                docs[name] = record
        return mapping, docs

    def run_case(self, method, source, mapping=None, docs=None, client=None, fuzz=True):
        case, fixture, source_directory = self.fixture(source)
        folder = self.method_root(method) / 'tasks' / case['case_id']
        path = folder / 'terminal.json'
        if path.is_file():
            existing = read(path)
            if existing['source_sha256'] != source['frozen_case_sha256']:
                raise ValueError(f'Cannot reuse a terminal with changed source evidence: {path}')
            return existing
        attempt = next_attempt(folder)
        attempt.mkdir()
        base = (case, fixture, source_directory, attempt, self.protocol)
        target = case['source_api']
        if method == 'craft':
            result = craft_adapter.run(*base, mapping, docs, client, folder / 'requests', fuzz=fuzz)
        elif method in ('crossprobe_flash', 'crossprobe_bert'):
            result = crossprobe.run(*base, mapping[target], docs, client, folder / 'requests')
        elif method == 'tensorscope':
            result = tensorscope_adapter.run(*base)
        else:
            result = xamt_adapter.run(*base, mapping[target])
        result.update(case_id=case['case_id'], source_api=target, method=method, attempt=str(attempt),
                      source_sha256=source['frozen_case_sha256'])
        write(path, result)
        return result

    def summarize(self, sources, methods=METHODS):
        metrics = {}
        for method in methods:
            directory = self.method_root(method)
            table, records = [], []
            for source in sources:
                path = directory / 'tasks' / source['case_id'] / 'terminal.json'
                if not path.is_file():
                    continue
                result = read(path)
                case, fixture, _ = self.fixture(source)
                if result['source_sha256'] != source['frozen_case_sha256']:
                    raise ValueError(f'Source mismatch in {path}')
                execution = result.get('execution') or (result.get('selected') or {}).get('execution') or {}
                actual = execution.get('code_path')
                if execution.get('executable') and sha(actual) != execution['code_sha256']:
                    raise ValueError(f'Selected target changed after execution: {actual}')
                audit = build_audit_record({**case, 'tf_api': source['source_api'],
                                           'source_code_path': str(fixture / 'source.py'),
                                           'inputs_path': str(fixture / 'inputs.npz'),
                                           'original_case': {'description': 'FreeFuzz argVS sample with frozen arguments',
                                                             'arguments': case['argument_values']},
                                           'source_preflight': {'status': 'eligible', **source}},
                                           method, {**execution, 'expected_api': result.get('target_api')}, actual)
                audit['frozen_case_path'] = str(fixture / 'frozen_case.json')
                audit['source_execution_path'] = str(Path(source['source_execution']) / 'execution.json')
                if method == 'tensorscope' and result.get('conversion'):
                    audit['converted_tf_operations'] = result['conversion'].get('tensorflow_operations')
                records.append(audit)
                table.append({'case_id': result['case_id'], 'source_api': result['source_api'],
                              'S': result['executable'], 'status': result['status'], 'terminal': str(path)})
            reviews_path, adjudication_path = directory / 'reviews.csv', directory / 'adjudications.json'
            reviews = read_review_csv(reviews_path) if reviews_path.is_file() else []
            adjudications = read(adjudication_path) if adjudication_path.is_file() else []
            audits = finalize_audits(records, reviews, adjudications=adjudications)
            if records:
                directory.mkdir(parents=True, exist_ok=True)
                export_audit_csv(records, directory / 'reviews_template.csv')
                write(directory / 'audits.json', audits)
            for row, audit in zip(table, audits):
                row.update(intent_label=audit['label'] if audit['executable'] else None,
                           intent_review=audit['review_status'], P=audit['counts_as_preserved'])
            write(directory / 'case_results.json', table)
            n, s, p = len(sources), sum(r['S'] for r in table), sum(r['P'] for r in table)
            pending = sum(a['review_status'] in ('pending', 'disagreement') for a in audits)
            complete = len(table) == n
            metrics[method] = {'N': n, 'completed': len(table), 'S': s, 'S_over_N': s / n if complete and n else None,
                               'P': p if complete and not pending else None, 'P_reviewed': p,
                               'intent_reviews_pending': pending, 'status_counts': dict(Counter(r['status'] for r in table))}
        write(self.root / 'summary.json', metrics)
        return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'run', 'summarize'])
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--cases-per-api', type=int)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--max-batches', type=int)
    args = parser.parse_args()
    campaign = Campaign(args.run_name)
    campaign.root.mkdir(parents=True, exist_ok=True)
    methods = tuple(dict.fromkeys(args.methods))
    with worker_lock(campaign.root):
        if args.phase == 'prepare':
            maximum = campaign.protocol['default_cases_per_api'] if args.cases_per_api is None else args.cases_per_api
            campaign.prepare_source(maximum)
            print(read(campaign.root / 'data' / 'prepared.json')['source_status_counts'])
            return
        config = campaign.verify_environment()
        sources = campaign.prepared()
        if args.phase == 'run':
            if config['kind'] != 'experiment':
                raise ValueError('Choose a formal run name and prepare its source cohort first.')
            if not sources:
                raise ValueError('No eligible source tests in this cohort.')
            if args.max_batches is not None and args.max_batches < 1:
                raise ValueError('max-batches must be positive.')
            client = Qwen(campaign.protocol) if any(method in MODEL_METHODS for method in methods) else None
            docs = read(campaign.docs_path)['apis']
            for method in methods:
                if method == 'craft':
                    mapping, method_docs = campaign.craft_inputs()
                elif method == 'tensorscope':
                    mapping, method_docs = None, docs
                else:
                    mapping, method_docs = campaign.prepare_matcher(method, client), docs
                done = 0
                limit = args.max_batches * campaign.protocol['batch_size'] if args.max_batches else len(sources)
                for source in sources:
                    terminal = campaign.method_root(method) / 'tasks' / source['case_id'] / 'terminal.json'
                    if terminal.is_file():
                        continue
                    campaign.run_case(method, source, mapping, method_docs, client)
                    done += 1
                    if done % campaign.protocol['batch_size'] == 0:
                        print(f'{method}: {done} newly completed cases', flush=True)
                    if done == limit:
                        break
        print(campaign.summarize(sources, methods))


if __name__ == '__main__':
    main()
