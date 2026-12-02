"""Locate the exact ONNX export when the converter rewrites its input."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from experiments.craft_vs_tensorscope.pytorch2tensorflow.code.tensorscope_adapter import stage
from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import worker_lock

from ..code.common import digest, read, sha, write
from ..code.run_experiment import Campaign
from .durable_runner import checkpoint_retries
from .model_relay import utc_now
from .run_batches import terminal_path


def verified_export(attempt, expected):
    for directory in ('export', 'export_replay'):
        candidate = attempt / directory / 'model.onnx'
        if candidate.is_file() and sha(candidate) == expected:
            return candidate
    raise ValueError(f'The originally exported ONNX artifact is missing: {attempt}.')


def converter_input(attempt, converted):
    if converted.get('frozen_kernel_initializers'):
        return attempt / 'conversion' / 'bound_kernels.onnx'
    return attempt / 'export' / 'model.onnx'


def recover_exports(campaign, sources):
    recovered = []
    for source in sources:
        cid = source['case_id']
        terminal = terminal_path(campaign, 'tensorscope', cid)
        if not terminal.is_file():
            continue
        result = read(terminal)
        exported = result['export']
        if exported['status'] != 'exported' or exported['exit_code'] != 0:
            continue
        attempt = Path(result['attempt'])
        expected = exported['onnx_sha256']
        try:
            verified_export(attempt, expected)
            continue
        except ValueError:
            pass
        converted = result['conversion']
        input_path = converter_input(attempt, converted)
        input_sha = sha(input_path)
        if converted['status'] == 'converted' and input_sha != converted['conversion_onnx_sha256']:
            raise ValueError(f'The rewritten converter input fingerprint differs for {cid}.')
        case, fixture, _ = campaign.fixture(source)
        replay = attempt / 'export_replay'
        exported_again = stage('export', case, fixture, replay, campaign.protocol, campaign.protocol['onnx_opset'])
        if (exported_again['status'] != 'exported' or exported_again['exit_code'] != 0
                or verified_export(attempt, expected) != replay / 'model.onnx'):
            raise ValueError(f'Unable to reconstruct the exact originally exported ONNX model for {cid}.')
        write(campaign.root / 'operations' / f'onnx_export_recovery_{cid}.json', {
            'recorded_utc': utc_now(), 'source_api': case['source_api'], 'case_id': cid,
            'original_export_sha256': expected, 'converter_input_postconversion_sha256': input_sha,
            'replayed_export': str(replay / 'model.onnx'), 'retained_converter_input': str(input_path),
            'tensorflow_graph_sha256': converted.get('graph_sha256'),
        })
        recovered.append(cid)
    return recovered


def batch_signature(report):
    return digest(report['methods']['tensorscope']['cases'])


def prepare_all_batches(campaign, sources):
    size = campaign.protocol['batch_size']
    evidence = campaign.root / 'onnx_evidence'
    with worker_lock(evidence):
        for offset in range(0, len(sources), size):
            subset = sources[offset:offset + size]
            batch = offset // size + 1
            name = f'batch_{batch:04d}.json'
            path = campaign.root / 'batches' / name
            while not path.is_file() or not read(path)['complete']:
                time.sleep(3)
            report = read(path)
            if report['source_case_ids'] != [s['case_id'] for s in subset]:
                raise ValueError(f'Unexpected TensorScope source cohort in batch {batch}.')
            signature = batch_signature(report)
            marker = evidence / name
            if marker.is_file() and read(marker)['terminal_signature'] == signature:
                continue
            recovered = recover_exports(campaign, subset)
            write(marker, {'terminal_signature': signature, 'recovered': recovered, 'checked_utc': utc_now()})
            print(f'Batch {batch} ONNX exports verified. Recovered {len(recovered)}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--await-batches', action='store_true')
    args = parser.parse_args()
    campaign = Campaign(args.run_name)
    campaign.verify_environment()
    sources = campaign.prepared()
    with checkpoint_retries():
        if args.await_batches:
            prepare_all_batches(campaign, sources)
        else:
            print({'recovered_onnx_exports': recover_exports(campaign, sources)})

