"""Direction-specific fixture, runtime and feedback regressions; no paid calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from baselines import fixed805 as adapter
from baselines.fixed805_execution import check_target, execute, diagnostic
from baselines.fixed805_inputs import source_case, input_bindings
from experiments.code.shared.checkpoints import atomic_json
from experiments.code.shared.fixtures import FrozenFixtures


class Fixed805Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        index, rows = adapter.cohort()
        self.row = next(r for r in rows if r['source_api'] == 'tf.math.abs')
        self.fixture = self.root / 'fixture'
        with FrozenFixtures(index.parent) as frozen:
            frozen.extract(self.row, self.fixture)
        self.config = json.loads(adapter.DEFAULT_PROTOCOL.read_text())

    def test_original_cohort_and_bindings(self):
        index, rows = adapter.cohort()
        self.assertEqual((len(rows), len({r['source_api'] for r in rows})), (805, 178))
        specs = input_bindings(self.fixture)
        self.assertTrue(specs)
        case = source_case(self.row, self.fixture)
        prompt = adapter.messages('dllens', case, (self.fixture / 'source.py').read_text(), {})[-1]['content']
        self.assertIn('def pytorch_call()', prompt)
        self.assertIn('PyTorch', prompt)
        self.assertNotIn('reference_outputs', prompt)

    def test_native_execution_and_diagnostic_separate_from_success(self):
        case = source_case(self.row, self.fixture)
        source = self.root / 'source'
        self.assertTrue(execute('tf', case, self.fixture, source, 60)['executable'])
        key = next(iter(case['input_bindings']))
        code = f'result = torch.abs(tensor({key!r}))'
        target = self.root / 'target'
        self.assertTrue(execute('torch', case, self.fixture, target, 60, code)['executable'])
        self.assertTrue(diagnostic(source, target, self.config)['agrees'])
        wrong = self.root / 'wrong'
        self.assertTrue(execute('torch', case, self.fixture, wrong, 60, code+' + 1')['executable'])
        self.assertFalse(diagnostic(source, wrong, self.config)['agrees'])

    def test_source_compute_and_file_reads_rejected(self):
        for code in ['import tensorflow as tf\nresult=tf.abs(1)', 'result=__import__("torch").zeros(1)', 'result=np.load("outputs.npz")']:
            with self.assertRaises(ValueError):
                check_target(code)

    def test_unknown_numeric_does_not_trigger_feedback(self):
        calls = []

        class Client:
            def ask(inner, conversation, path):
                calls.append(path)
                atomic_json(path, {'status': 'completed', 'response': {'usage': {}}})
                return 'result = torch.abs(tensor("input_0"))'

        def execute_fake(framework, case, fixture, evidence, timeout, body):
            evidence.mkdir(parents=True)
            (evidence / 'target.py').write_text(body+'\n')
            value = {'executable': True, 'status': 'executed'}
            atomic_json(evidence / 'execution.json', value)
            return value

        with patch.object(adapter, 'execute', execute_fake), patch.object(adapter, 'diagnostic', return_value={'agrees': None}):
            result = adapter.run_case('dllens', self.row, self.fixture, self.root/'run/cases'/self.row['case_id'], {}, {}, Client(), self.config, 'fixed')
        self.assertEqual(len(calls), 1)
        self.assertEqual(result['S'], 1)

    def test_transport_error_preserves_successful_first_attempt(self):
        calls = []

        class Client:
            def ask(inner, conversation, path):
                calls.append(path)
                if len(calls) == 2:
                    atomic_json(path, {'status': 'transport_error', 'transport': [{'http_status': None}]})
                    raise adapter.GenerationTransportError('ReadTimeout')
                atomic_json(path, {'status': 'completed', 'response': {'usage': {}}})
                return 'result = torch.abs(tensor("input_0"))'

        def execute_fake(framework, case, fixture, evidence, timeout, body):
            evidence.mkdir(parents=True)
            (evidence / 'target.py').write_text(body+'\n')
            value = {'executable': True, 'status': 'executed'}
            atomic_json(evidence / 'execution.json', value)
            return value

        with patch.object(adapter, 'execute', execute_fake), patch.object(adapter, 'diagnostic', return_value={'agrees': False}):
            result = adapter.run_case('dllens', self.row, self.fixture, self.root/'run/cases'/self.row['case_id'], {}, {}, Client(), self.config, 'fixed')
        self.assertEqual(len(calls), 2)
        self.assertEqual((result['S_first'], result['S'], result['selected_attempt']), (1, 1, 1))

    def test_recorded_timeout_never_resends(self):
        import requests
        client = adapter.RecordedModel(self.config, 'fixture-not-a-key')
        path = self.root / 'request.json'
        with patch('requests.post', side_effect=requests.exceptions.ReadTimeout('fixture')) as post:
            for _ in range(2):
                with self.assertRaises(adapter.GenerationTransportError):
                    client.ask([{'role': 'user', 'content': 'fixture'}], path)
            self.assertEqual(post.call_count, 1)
        self.assertEqual(json.loads(path.read_text())['status'], 'transport_error')


if __name__ == '__main__':
    unittest.main()
