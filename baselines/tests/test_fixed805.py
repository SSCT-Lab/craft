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
        code = f'result = torch.abs(tensor({key!r}))\nprint("CORE_EXECUTED", type(result).__name__)'
        target = self.root / 'target'
        self.assertTrue(execute('torch', case, self.fixture, target, 60, code)['executable'])
        self.assertTrue(diagnostic(source, target, self.config)['agrees'])
        wrong = self.root / 'wrong'
        self.assertTrue(execute('torch', case, self.fixture, wrong, 60, code+'\nresult = result + 1')['executable'])
        self.assertFalse(diagnostic(source, wrong, self.config)['agrees'])

    def test_source_compute_and_file_reads_rejected(self):
        for code in ['import tensorflow as tf\nresult=tf.abs(1)', 'result=__import__("torch").zeros(1)', 'result=np.load("outputs.npz")', 'result = tensor("input_0").__class__', 'result = torch.__dict__']:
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

    def test_identical_completed_request_is_reused_without_network(self):
        from experiments.code.shared.checkpoints import digest, json_digest
        messages = [{'role': 'user', 'content': 'unchanged input'}]
        c = self.config
        payload = {'model': c['model'], 'messages': messages, 'temperature': c['temperature'],
                   'enable_thinking': c['enable_thinking'], 'max_tokens': c['max_output_tokens'], 'stream': False}
        old = self.root / 'old.json'
        response = {'model': c['model'], 'choices': [{'message': {'content': 'original candidate'}}],
                    'usage': {'prompt_tokens': 12, 'completion_tokens': 2, 'total_tokens': 14}}
        atomic_json(old, {'status': 'completed', 'request': payload, 'request_sha256': json_digest(payload),
                          'transport': [{'attempt': 1, 'http_status': 200}], 'response': response})
        pool = self.root / 'pool.json'
        atomic_json(pool, {'files': {'cases/example/attempt_1/request.json':
                    {'path': str(old), 'sha256': digest(old), 'request_sha256': json_digest(payload)}}})
        client = adapter.RecordedModel(c, 'fixture-not-a-key', pool)
        path = self.root / 'new/cases/example/attempt_1/request.json'
        with patch('requests.post', side_effect=AssertionError('No request may be resent')):
            self.assertEqual(client.ask(messages, path), 'original candidate')
        copied = json.loads(path.read_text())
        self.assertEqual(copied['response'], response)
        self.assertEqual(copied['reused_from']['sha256'], digest(old))
        changed_response = json.loads(json.dumps(response))
        changed_response['choices'][0]['message']['content'] = 'new candidate'
        different = self.root / 'different/cases/example/attempt_1/request.json'
        with patch('requests.post') as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = changed_response
            self.assertEqual(client.ask([{'role': 'user', 'content': 'different input'}], different), 'new candidate')
            self.assertEqual(post.call_count, 1)
        self.assertNotIn('reused_from', json.loads(different.read_text()))

    def test_unknown_reused_request_remains_unknown_without_resend(self):
        from experiments.code.shared.checkpoints import digest, json_digest
        messages = [{'role': 'user', 'content': 'unchanged input'}]
        c = self.config
        payload = {'model': c['model'], 'messages': messages, 'temperature': c['temperature'],
                   'enable_thinking': c['enable_thinking'], 'max_tokens': c['max_output_tokens'], 'stream': False}
        old = self.root / 'old.json'
        atomic_json(old, {'status': 'dispatched', 'request': payload, 'request_sha256': json_digest(payload), 'transport': []})
        pool = self.root / 'pool.json'
        atomic_json(pool, {'files': {'cases/example/attempt_1/request.json':
                    {'path': str(old), 'sha256': digest(old), 'request_sha256': json_digest(payload)}}})
        client = adapter.RecordedModel(c, 'fixture-not-a-key', pool)
        path = self.root / 'new/cases/example/attempt_1/request.json'
        with patch('requests.post', side_effect=AssertionError('No request may be resent')):
            with self.assertRaises(adapter.GenerationTransportError):
                client.ask(messages, path)
        saved = json.loads(path.read_text())
        self.assertEqual(saved['status'], 'transport_error')
        self.assertEqual(len(saved['transport']), 1)
        self.assertNotIn('response', saved)


if __name__ == '__main__':
    unittest.main()
