"""Verify the TensorScope artifacts and the shared PT→TF comparison metrics."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..code.common import read, sha, write
from ..code.run_experiment import Campaign
from .durable_runner import checkpoint_retries
from .model_relay import utc_now
from .run_batches import terminal_path
from .run_tensorscope import METHOD, METHODS, shared_sources
from .tensorscope_artifacts import batch_signature, converter_input, verified_export
from .verify_final import require, verify, verify_reference_runs


def verify_conversions(campaign, sources):
    counts = Counter()
    for source in sources:
        cid = source['case_id']
        result = read(terminal_path(campaign, METHOD, cid))
        attempt = Path(result['attempt'])
        exported = result['export']
        if exported['status'] != 'exported' or exported['exit_code'] != 0:
            require(result['status'] == 'torch_onnx_export_failed' and not result['executable'],
                    f'Invalid ONNX export failure terminal: {cid}.')
            continue
        counts['onnx_exports_checked'] += 1
        model = attempt / 'export' / 'model.onnx'
        if verified_export(attempt, exported['onnx_sha256']) != model:
            counts['exact_replayed_exports_checked'] += 1
        require(exported['opset'] == campaign.protocol['onnx_opset']
                and all(exported[k] == v for k, v in read(attempt / 'export' / 'stage.json').items()),
                f'The actual ONNX export differs from the terminal: {cid}.')

        converted = result['conversion']
        if converted['status'] != 'converted' or converted['exit_code'] != 0:
            require(result['status'] == converted['status'] and not result['executable'],
                    f'Invalid TensorFlow conversion failure terminal: {cid}.')
            continue
        counts['converted_graphs_checked'] += 1
        directory = attempt / 'conversion'
        graph = directory / 'graph.pb'
        constraint = read(directory / 'joint_constraints.json')
        case, fixture, _ = campaign.fixture(source)
        observations = {name: {field: case['tensors'][name][field] for field in ('dtype', 'shape')}
                        for name in exported['inputs']}
        require(constraint['observed'] == observations and constraint['intersection']['satisfiable']
                and constraint['intersection']['solver_status'] == 'sat',
                f'The recorded Z3 input check differs from the frozen case: {cid}.')
        counts['satisfiable_intersections_checked'] += 1
        kernels = converted['frozen_kernel_initializers']
        bound_model = converter_input(attempt, converted)
        live_inputs = {name for name, _ in converted['input_bindings']}
        require(sha(graph) == converted['graph_sha256'] and sha(bound_model) == converted['conversion_onnx_sha256']
                and all(converted[k] == v for k, v in read(directory / 'stage.json').items())
                and not live_inputs.intersection(kernels)
                and live_inputs.union(kernels) == set(exported['inputs'])
                and len(converted['output_bindings']) == len(exported['outputs']),
                f'The converted graph or frozen bindings differ: {cid}.')
        if kernels:
            counts['cases_with_frozen_kernel_bindings_checked'] += 1
            with np.load(fixture / 'inputs.npz', allow_pickle=False) as archive:
                for name, spec in kernels.items():
                    array = archive[name]
                    require(spec['shape'] == list(array.shape) and spec['dtype'] == str(array.dtype)
                            and spec['sha256'] == sha256(array.tobytes()).hexdigest(),
                            f'A converted kernel differs from its frozen bytes: {cid} {name}.')
        if result['executable']:
            packet = read(campaign.root / 'intent_review' / 'packets' / METHOD / f'{cid}.json')
            evidence = packet['evidence']['target']['converted_graph']
            require(evidence['tensorflow_graph']['sha256'] == converted['graph_sha256']
                    and set(evidence['tensorflow_graph']['operators']) == set(converted['tensorflow_operations'])
                    and evidence['onnx']['inputs'] == exported['inputs']
                    and evidence['input_bindings'] == converted['input_bindings']
                    and evidence['joint_input_constraints'] == constraint['intersection'],
                    f'The assessed conversion graph differs from the native target: {cid}.')
            counts['intent_graph_evidence_checked'] += 1
    return dict(counts)


def verify_tensorscope(campaign):
    sources = shared_sources(campaign)
    verification = verify(campaign, METHODS, persist=False)
    baselines = verify_reference_runs(campaign, METHODS, verification['batches'])
    for batch in range(1, verification['batches'] + 1):
        name = f'batch_{batch:04d}.json'
        report = read(campaign.root / 'batches' / name)
        marker = read(campaign.root / 'onnx_evidence' / name)
        require(marker['terminal_signature'] == batch_signature(report),
                f'ONNX evidence checkpoints differ from batch {batch}.')
    conversions = verify_conversions(campaign, sources)
    require(conversions.get('intent_graph_evidence_checked', 0) == verification['methods'][METHOD]['S'],
            'Graph evidence does not cover all runnable TensorScope cases.')
    verification.update(baseline_runs=baselines, common_batch_ids_verified=True,
                        same_intent_protocol=True, onnx_opset=campaign.protocol['onnx_opset'],
                        verified_utc=utc_now(), **conversions)
    write(campaign.root / 'final_verification.json', verification)
    return verification


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    with checkpoint_retries():
        print(verify_tensorscope(Campaign(parser.parse_args().run_name)))

