"""Seed-anchored TensorScope adaptation, with converter-backed executable artifacts.

The experiment evaluates reuse of existing tests, so fixed source values are never
resampled to manufacture migration success. Runtime errors refine constraints;
if a learned constraint rejects the seed, that migration fails. Generated samples
are a separate lineage and cannot increment original-seed S/P. This is a modern,
restricted paper-guided reimplementation, not recovery of the authors' software.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from tensorscope_constraints import JointConstraints, ConstraintSet, ParameterDomain, error_constraints, RangeExtension
from tensorscope_counterparts import (lift_source, build_tensorflow_function,
    collect_joint_constraints, counterpart_record, sha256)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


class PythonCoverage:
    """Python-only line instrumentation; never represented as C++ kernel coverage."""
    def __init__(self): self.lines = set()
    def trace(self, frame, event, arg):
        filename = frame.f_code.co_filename.replace('\\', '/')
        if event == 'line' and any(part in filename for part in ('/onnx2torch/', '/tf2onnx/')):
            self.lines.add(f'{filename}:{frame.f_lineno}')
        return self.trace
    def __enter__(self):
        self.previous = sys.gettrace()
        sys.settrace(self.trace)
        return self
    def __exit__(self, *args): sys.settrace(self.previous)


def _template(value):
    import tensorflow as tf
    if isinstance(value, dict): return {'dict': {str(k): _template(value[k]) for k in sorted(value)}}
    if isinstance(value, tuple): return {'tuple': [_template(v) for v in value]}
    if isinstance(value, list): return {'list': [_template(v) for v in value]}
    if tf.is_tensor(value): return {'tensor': True}
    raise ValueError('Non-tensor output structure cannot be converted faithfully')


def target_script(onnx_path, source_inputs_path, bindings, input_names, template):
    """Standalone target uses NumPy + ONNX converter + torch; no TF dependency."""
    by_name = {b['name']: b for b in bindings}
    ordered = []
    for raw_name in input_names:
        name = raw_name.split(':')[0]
        if name not in by_name: raise ValueError('ONNX input cannot be traced to frozen source: ' + raw_name)
        ordered.append(by_name[name])
    # Loading ModelProto in memory avoids onnx2torch Windows temporary-file locks.
    return f'''# TensorScope converter-backed counterpart; frozen source input lineage.
from pathlib import Path
import json
import sys
import numpy as np
import torch
import onnx
from onnx2torch import convert
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from numeric_oracle import save_outputs
_arrays = np.load(Path({str(Path(source_inputs_path).resolve())!r}), allow_pickle=False)
_bindings = {ordered!r}
_inputs = []
for _binding in _bindings:
    _value = np.array(_arrays[_binding['key']], copy=True)
    _dtype = _binding['dtype'] or str(_value.dtype)
    if not hasattr(torch, _dtype):
        raise TypeError('Target cannot preserve declared dtype ' + _dtype)
    _inputs.append(torch.as_tensor(_value, dtype=getattr(torch, _dtype)))
_arrays.close()
_model = convert(onnx.load({str(Path(onnx_path).resolve())!r}))
_model.eval()
with torch.no_grad():
    _raw_result = _model(*_inputs)
_flat = iter(_raw_result if isinstance(_raw_result, (list, tuple)) else [_raw_result])
_template = {template!r}
def _restore(_node):
    if 'tensor' in _node: return next(_flat)
    if 'tuple' in _node: return tuple(_restore(v) for v in _node['tuple'])
    if 'list' in _node: return [_restore(v) for v in _node['list']]
    return {{k: _restore(v) for k, v in _node['dict'].items()}}
result = _restore(_template)
try:
    save_outputs({str(Path(onnx_path).resolve().parent / 'target_outputs.npz')!r}, result)
except Exception as _diagnostic_error:
    print('NUMERIC_DIAGNOSTIC_SAVE_FAILED', type(_diagnostic_error).__name__)
print('CORE_EXECUTED', type(result).__name__)
'''


def conversion_worker(request):
    """Build actual graph, populated constraints and executable target artifacts."""
    import onnx
    import tf2onnx
    from onnx2torch import convert
    directory = Path(request['directory'])
    result = {'status': 'preparing', 'executable': False, 'attempts': [], 'fuzz_attempts': [],
              'implementation': 'paper_guided_converter_backed_seed_reconstruction',
              'coverage_kind': 'converter_python_lines_only', 'target_code_path': None}
    coverage = PythonCoverage()
    lifted = observations = source_constraints = target_constraints = None
    try:
        lifted = lift_source(request['source_code_path'])
        # Explicit override prevents reading source.py's embedded historical path.
        lifted['source_inputs_path'] = request['source_inputs_path']
        function, specs, tensors, observations, concrete = build_tensorflow_function(lifted, request['source_inputs_path'])
        try:
            from numeric_oracle import save_outputs
            save_outputs(directory / 'source_outputs.npz', concrete(*tensors))
        except Exception as diagnostic_error:
            result['source_numeric_diagnostic_error'] = f'{type(diagnostic_error).__name__}: {diagnostic_error}'
        write_json(directory / 'source_lift.json', lifted)
        write_json(directory / 'source_observations.json', observations)
        if not specs:
            raise ValueError('Source has no frozen tensor inputs; conversion would constant-fold the test')
        result['status'] = 'converting'
        with coverage:
            model, _ = tf2onnx.convert.from_function(function, input_signature=specs,
                opset=int(request.get('opset', 17)), output_path=None)
            model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
            onnx.checker.check_model(model)
            # In-memory ModelProto is important on Windows.
            torch_model = convert(model)
        path = directory / 'counterpart.onnx'
        onnx.save_model(model, str(path))
        counterpart = counterpart_record(concrete, model, torch_model, lifted)
        write_json(directory / 'counterpart.json', counterpart)
        source_constraints, target_constraints, implementation_sources = collect_joint_constraints(concrete, model, observations)
        joint = JointConstraints(source_constraints, target_constraints)
        verdict = joint.check_observations(observations)
        constraint_record = {'source': source_constraints.to_dict(), 'target': target_constraints.to_dict(),
                             'seed_verdict': verdict, 'implementation_sources': implementation_sources,
                             'constraint_coverage': 'TF OpDefs + concrete signatures + ONNX schemas + supported PyTorch meta predicates; no compiled C++ extraction'}
        write_json(directory / 'joint_constraints.json', constraint_record)
        result.update(counterpart_graph_path=str(directory / 'counterpart.json'), joint_constraints_path=str(directory / 'joint_constraints.json'))
        if not verdict['satisfiable']:
            result['status'] = 'joint_constraints_reject_frozen_seed'
            return result
        script = target_script(path, request['source_inputs_path'], lifted['bindings'],
                               [v.name for v in model.graph.input], _template(concrete.structured_outputs))
        target = directory / 'converted_target.py'
        target.write_text(script, encoding='utf-8')
        result.update(status='target_ready', target_code_path=str(target), source_input_sha256=sha256(request['source_inputs_path']),
                      source_code_sha256=sha256(request['source_code_path']), onnx_sha256=sha256(path))
    except Exception as exc:
        message = f'{type(exc).__name__}: {exc}'
        names = list(observations or {})
        learned = error_constraints(message, names)
        feedback = {'message': message, 'learned_constraints': learned, 'seed_changed': False,
                    'transition': 'unrecognized_error_no_repair'}
        if learned and source_constraints and target_constraints:
            target_constraints.predicates.extend(learned)
            check = JointConstraints(source_constraints, target_constraints).check_observations(observations)
            feedback.update(seed_verdict=check, transition='constraint_refined_seed_rejected' if not check['satisfiable'] else 'constraint_refined_no_seed_edit')
        result.update(status='conversion_or_constraint_failure', error=message, error_feedback=feedback)
        (directory / 'failure_traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
    finally:
        result['python_coverage'] = sorted(coverage.lines)
        write_json(directory / 'conversion_result.json', result)
    return result


class TensorScopeAdapter:
    def __init__(self, output_root, python_executable=None, timeout=120, execution_timeout=60, max_repairs=3, opset=17):
        self.output_root, self.python_executable = Path(output_root), python_executable or sys.executable
        self.timeout, self.max_repairs, self.opset = timeout, max_repairs, opset
        self.execution_timeout = execution_timeout

    def explore_descendants(self, joint, execute_sample, *, max_cases, seed=0, **kwargs):
        """Optional §3.3–3.4 campaign; never invoked by original migration run()."""
        return run_generated_campaign(joint, execute_sample, max_cases=max_cases, seed=seed,
                                      max_repairs=self.max_repairs, **kwargs)

    def run(self, case):
        from execution import child_environment, _terminate_tree, execute_target
        case_id = case['case_id']
        directory = self.output_root / case_id
        directory.mkdir(parents=True, exist_ok=False)
        result = {'case_id': case_id, 'method': 'tensorscope', 'status': 'pending', 'executable': False,
                  'target_code_path': None, 'attempts': [], 'fuzz_attempts': [], 'core_intent': 'unreviewed',
                  'original_migration': True, 'llm_requests': 0}
        result['repair_policy'] = 'Frozen original seed: terminal if no proven representation-only repair; descendant input refinement is separate'
        if case.get('source_preflight', {}).get('status', 'eligible') != 'eligible':
            result['status'] = 'source_not_eligible'
            write_json(directory / 'result.json', result)
            return result
        source = Path(case['source_code_path']).resolve()
        inputs = Path(case.get('source_inputs_path') or source.with_suffix('.npz')).resolve()
        request = {'directory': str(directory.resolve()), 'source_code_path': str(source),
                   'source_inputs_path': str(inputs), 'opset': self.opset, 'case_id': case_id}
        request_path = directory / 'conversion_request.json'
        write_json(request_path, request)
        started = time.monotonic()
        options = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session': True}
        with (directory / 'conversion_stdout.txt').open('wb') as out, (directory / 'conversion_stderr.txt').open('wb') as err:
            proc = subprocess.Popen([self.python_executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--worker', str(request_path.resolve())],
                                    cwd=str(directory.resolve()), env=child_environment(case.get('seed', 20261116)),
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=err, **options)
            try: proc.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                result['termination'] = _terminate_tree(proc)
                proc.wait(timeout=10)
                result['status'] = 'conversion_timeout'
        result['conversion_elapsed_seconds'] = round(time.monotonic()-started, 6)
        if result['status'] == 'conversion_timeout':
            write_json(directory / 'result.json', result)
            return result
        saved = directory / 'conversion_result.json'
        if not saved.is_file():
            result.update(status='conversion_worker_failed', returncode=proc.returncode)
            write_json(directory / 'result.json', result)
            return result
        converted = json.loads(saved.read_text(encoding='utf-8'))
        result.update(converted)
        if converted.get('target_code_path'):
            code = Path(converted['target_code_path']).read_text(encoding='utf-8')
            execution = execute_target(code, directory / 'execution', python_executable=self.python_executable,
                                       timeout_seconds=self.execution_timeout, seed=case.get('seed', 20261116))
            result.update(execution=execution, executable=execution['executable'],
                          target_code_path=execution['target_code_path'], status='completed' if execution['executable'] else 'target_execution_failed')
            result['attempts'].append({'stage': 'original_migration', 'execution': execution})
            if execution['executable']:
                try:
                    from numeric_oracle import compare_output_files
                    result['numeric_diagnostic'] = compare_output_files(directory / 'source_outputs.npz', directory / 'target_outputs.npz', atol=1e-5, rtol=1e-5)
                    write_json(directory / 'numeric_diagnostic.json', result['numeric_diagnostic'])
                except Exception as diagnostic_error:
                    result['numeric_diagnostic_error'] = f'{type(diagnostic_error).__name__}: {diagnostic_error}'
            if not execution['executable']:
                self._refine_after_runtime_error(directory, result)
        write_json(directory / 'result.json', result)
        return result

    def _refine_after_runtime_error(self, directory, result):
        """Connect target exceptions to constraint refinement; never silently resample."""
        path = directory / 'joint_constraints.json'
        if not path.is_file(): return
        record = json.loads(path.read_text(encoding='utf-8'))
        observations = json.loads((directory / 'source_observations.json').read_text(encoding='utf-8'))
        message = Path(result['execution']['stderr_path']).read_text(encoding='utf-8', errors='replace')
        learned = error_constraints(message, observations)
        feedback = {'learned_constraints': learned, 'source_values_changed': False,
                    'transition': 'unrecognized_runtime_error_no_repair'}
        if learned:
            def rebuild(value):
                return ConstraintSet([ParameterDomain(**p) for p in value['parameters']], value['predicates'], value['unsupported'])
            a, b = rebuild(record['source']), rebuild(record['target'])
            b.predicates.extend(learned)
            check = JointConstraints(a, b).check_observations(observations)
            feedback.update(seed_verdict=check, refined_target=b.to_dict(),
                            transition='refined_constraints_reject_original_seed' if not check['satisfiable'] else 'refined_constraints_no_safe_seed_preserving_repair')
        result['error_feedback'] = feedback
        write_json(directory / 'runtime_constraint_refinement.json', feedback)


def _observations(arrays, solution):
    import numpy as np
    observations = {}
    for name, value in arrays.items():
        obs = {'kind': solution[name]['kind'], 'dtype': solution[name]['dtype'],
               'shape': list(value.shape), 'element_count': int(value.size)}
        if value.dtype.kind in 'biuf':
            obs['nonfinite_count'] = int(np.count_nonzero(~np.isfinite(value)))
            if value.size and not obs['nonfinite_count']:
                cast = int if value.dtype.kind in 'biu' else float
                obs.update(minimum=cast(value.min()), maximum=cast(value.max()))
                if value.size == 1: obs['value'] = cast(value.reshape(-1)[0])
        observations[name] = obs
    return observations


def generate_new_inputs(joint, *, region='intersection', count=1, seed=0, sampling=None):
    """Generate actual jointly-valid arrays; rejected random draws never escape.

    Uniform draws are checked against the selected SMT region. If rare numeric
    relations defeat rejection sampling, a solver chooses a constant feasible
    tensor value while enforcing min=value=max. Unsupported dtypes are explicit.
    """
    import numpy as np
    from tensorscope_constraints import DTYPE_ID, KIND_ID
    rng = np.random.default_rng(seed)
    sampling = copy.deepcopy(sampling or {})
    configurations = joint.solutions(region, limit=max(1, min(count, 32)), restrictions=sampling)
    if not configurations: return
    z3 = joint.z3
    for index in range(count):
        solution = configurations[index % len(configurations)]
        arrays = None
        for draw in range(33):
            current = {}
            for name, item in solution.items():
                shape, dtype = item['shape'], item['dtype']
                if math_product(shape) > 1000000: raise ValueError('Generated sample exceeds resource bound')
                if dtype not in ('bool', 'uint8', 'int8', 'uint16', 'int16', 'int32', 'int64', 'uint32', 'uint64', 'float16', 'float32', 'float64'):
                    raise ValueError('Generator needs explicit dtype construction for ' + dtype)
                domains = [p for p in joint.source.parameters if p.name == name]
                if region == 'intersection': domains += [p for p in joint.target.parameters if p.name == name]
                if region == 'target_only': domains = [p for p in joint.target.parameters if p.name == name]
                intervals = [p.value for p in domains if p.value]
                low = max(v[0] for v in intervals) if intervals else -1
                high = min(v[1] for v in intervals) if intervals else 1
                if 'value' in sampling.get(name, {}):
                    lo, hi = sampling[name]['value']
                    low, high = max(low, lo), min(high, hi)
                if low > high: raise ValueError('No feasible sampling interval')
                if dtype == 'bool': value = rng.integers(0, 2, size=shape).astype(bool)
                elif dtype.startswith(('int', 'uint')):
                    info = np.iinfo(dtype)
                    import math
                    lo = max(info.min, low if isinstance(low, int) else math.ceil(low))
                    hi = min(info.max, high if isinstance(high, int) else math.floor(high))
                    if lo > hi: raise ValueError('Empty integer sampling interval')
                    value = rng.integers(lo, hi, size=shape, dtype=np.dtype(dtype), endpoint=True)
                else: value = rng.uniform(low, high, size=shape).astype(dtype)
                current[name] = value
            if joint.check_observations(_observations(current, solution), region=region)['satisfiable']:
                arrays = current
                break
        if arrays is None:
            solver = joint.solver(region)
            for name, item in solution.items():
                v = joint.symbols[name]
                solver.add(v['kind'] == KIND_ID[item['kind']], v['dtype'] == DTYPE_ID[item['dtype']], v['rank'] == len(item['shape']))
                solver.add(*[z3.Select(v['shape'], i) == n for i, n in enumerate(item['shape'])])
                solver.add(v['minimum'] == v['value'], v['maximum'] == v['value'])
                if item['dtype'].startswith(('int', 'uint')) or item['dtype'] == 'bool': solver.add(z3.IsInt(v['value']))
                if item['dtype'].startswith(('int', 'uint')):
                    info = np.iinfo(item['dtype'])
                    solver.add(v['value'] >= int(info.min), v['value'] <= int(info.max))
                if item['dtype'] == 'bool': solver.add(v['value'] >= 0, v['value'] <= 1)
                if 'value' in sampling.get(name, {}):
                    lo, hi = sampling[name]['value']
                    solver.add(v['value'] >= lo, v['value'] <= hi)
            if solver.check() != z3.sat:
                raise ValueError('Cannot materialize a jointly valid array within sampling/resource bounds')
            model, arrays = solver.model(), {}
            for name, item in solution.items():
                number = model.eval(joint.symbols[name]['value'], model_completion=True)
                fraction = number.as_fraction()
                value = int(fraction) if fraction.denominator == 1 else float(fraction)
                arrays[name] = np.full(item['shape'], value, dtype=item['dtype'])
            if not joint.check_observations(_observations(arrays, solution), region=region)['satisfiable']:
                raise ValueError('Materialized SMT solution fails actual-array regional check')
        yield {'lineage': 'generated_descendant', 'counts_as_original_migration': False,
               'index': index, 'region': region, 'solution': solution, 'arrays': arrays,
               'sampling': copy.deepcopy(sampling), 'observations': _observations(arrays, solution)}


def math_product(shape):
    import math
    return math.prod(shape)


def _inner_interval(lo, hi, *, integer=False):
    if integer and isinstance(lo, int) and isinstance(hi, int):
        quarter = (hi-lo)//4
        return lo+quarter, hi-quarter
    mid = (lo+hi)/2
    return (lo+mid)/2, (hi+mid)/2


def run_generated_campaign(joint, execute_sample, *, max_cases, seed=0, stagnation_threshold=1000, initial_sampling=None, max_repairs=3):
    """Connected optional descendant generator/error/refinement/range loop.

    execute_sample must retrace/execute the provided arrays. It returns observed
    Python coverage and optionally error_message. Both expanded value intervals
    and admissible appended singleton dimensions affect the NEXT generated case.
    Unknown errors remain explicit; no original migration metric is returned.
    """
    schedule, records = RangeExtension(stagnation_threshold), []
    sampling = copy.deepcopy(initial_sampling or {})
    consecutive_errors = 0
    for domain in joint.source.parameters:
        limits = [p.value for p in joint.source.parameters + joint.target.parameters if p.name == domain.name and p.value]
        lo, hi = (max(v[0] for v in limits), min(v[1] for v in limits)) if limits else (-1, 1)
        integer = all(dtype.startswith(('int', 'uint')) or dtype == 'bool' for dtype in domain.dtypes)
        sampling.setdefault(domain.name, {}).setdefault('value', _inner_interval(lo, hi, integer=integer))
        if domain.shape is not None and all(n is not None for n in domain.shape):
            sampling[domain.name].setdefault('shape', list(domain.shape))
    for index in range(max_cases):
        try:
            item = next(generate_new_inputs(joint, count=1, seed=seed+index, sampling=sampling))
        except (StopIteration, ValueError) as exc:
            records.append({'index': index, 'lineage': 'generated_descendant', 'counts_as_original_migration': False,
                            'status': 'generation_unavailable', 'reason': type(exc).__name__ + ': ' + str(exc)})
            break
        item['index'] = index
        outcome = execute_sample(item)
        record = {'index': index, 'lineage': item['lineage'], 'sampling_used': copy.deepcopy(sampling),
                  'counts_as_original_migration': False, 'outcome': outcome}
        message = outcome.get('error_message')
        if message:
            consecutive_errors += 1
            learned = error_constraints(message, joint.symbols)
            record['learned_constraints'] = learned
            if learned:
                updated = copy.deepcopy(joint.target)
                updated.predicates.extend(learned)
                joint = JointConstraints(joint.source, updated)
                record['refinement_applied_to_next_generation'] = True
                # Runtime refinement can invalidate the previous sampling window;
                # widen it back to the known domain so the solver can repair it.
                for name in joint.symbols:
                    sampling.get(name, {}).pop('value', None)
            if consecutive_errors >= max_repairs:
                record['status'] = 'descendant_error_refinement_budget_exhausted'
                records.append(record)
                break
        else:
            consecutive_errors = 0
        if schedule.observe(outcome.get('python_coverage', [])):
            extensions = []
            for domain in joint.source.parameters:
                limits = [p.value for p in joint.source.parameters + joint.target.parameters if p.name == domain.name and p.value]
                lo, hi = (max(v[0] for v in limits), min(v[1] for v in limits)) if limits else (-1, 1)
                interval = sampling.get(domain.name, {}).get('value', (lo, hi))
                expanded = RangeExtension.expand(*interval, lo, hi)
                sampling.setdefault(domain.name, {})['value'] = expanded
                extension = {'parameter': domain.name, 'sampling_range': expanded}
                previous_shape = sampling[domain.name].get('shape', item['solution'][domain.name]['shape'])
                proposal = copy.deepcopy(sampling)
                proposal[domain.name]['shape'] = list(previous_shape)+[1]
                if joint.solutions(limit=1, restrictions=proposal):
                    sampling = proposal
                    extension['shape'] = proposal[domain.name]['shape']
                    extension['shape_requires_callback_retrace'] = True
                else: extension['shape_extension'] = 'rejected_by_joint_constraints'
                extensions.append(extension)
            record['range_extension'] = {'next_threshold': schedule.threshold, 'applied': extensions}
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path, required=True)
    args = parser.parse_args()
    conversion_worker(json.loads(args.worker.read_text(encoding='utf-8')))


if __name__ == '__main__': main()
