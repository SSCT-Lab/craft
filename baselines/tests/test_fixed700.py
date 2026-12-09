"""Protocol and checkpoint regressions; never call a paid provider."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from baselines.fixed700 import (DEFAULT_PROTOCOL, RecordedModel, cohort, freeze, messages,
                                python_code, summarize)
from experiments.code.shared.checkpoints import atomic_json
from baselines.fixed700_reconcile import reconcile
from baselines.fixed700_report import oracle_availability_audit, sent_requests
from baselines.fixed700_evidence import pack, verify


class FixedCohortTests(unittest.TestCase):
    def test_request_accounting_includes_timeout_after_rate_limit(self):
        self.assertEqual(sent_requests({'status': 'completed', 'transport': [{'http_status': 200}]}), 1)
        self.assertEqual(sent_requests({'status': 'dispatched', 'transport': []}), 1)
        self.assertEqual(sent_requests({'status': 'dispatched', 'transport': [{'http_status': 429}]}), 2)

    def test_source_cohort_has_original_700_ids(self):
        _, cases = cohort()
        self.assertEqual(len(cases), 700)
        self.assertEqual(len({r['source_api'] for r in cases}), 350)

    def test_changed_frozen_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'config.json'
            freeze(p, {'model': 'one'})
            freeze(p, {'model': 'one'})
            with self.assertRaises(ValueError): freeze(p, {'model': 'two'})

    def test_thinking_and_model_drift_are_rejected_even_from_cache(self):
        config = json.loads(DEFAULT_PROTOCOL.read_text())
        client = RecordedModel(config, 'never-used')
        value = {'model': config['model'], 'choices': [{'message': {'content': 'code'}}],
                 'usage': {'prompt_tokens': 1, 'completion_tokens': 2}}
        client.validate(value)
        for bad in [dict(value, model='rolling-alias'), dict(value, usage={})]:
            with self.assertRaises(RuntimeError): client.validate(bad)
        bad = copy.deepcopy(value)
        bad['choices'][0]['message']['reasoning_content'] = 'reasoning'
        with self.assertRaises(RuntimeError): client.validate(bad)

    def test_function_adapter_and_json_failures(self):
        code = python_code('```python\ndef tensorflow_call():\n    return tensor("x")\n```', 'dllens')
        self.assertTrue(code.endswith('result = tensorflow_call()\n'))
        self.assertEqual(python_code('{"code":"result = tensor(\"x\")"}'.replace('("x")', '(\\"x\\")'), 'mirrorfuzz'), 'result = tensor("x")')
        with self.assertRaises(ValueError): python_code('{"code":3}', 'mirrorfuzz')

    def test_partial_results_are_not_final_rates_or_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            atomic_json(p / 'campaign.json', {'N': 700, 'method': 'dllens'})
            s = summarize(p)
            self.assertFalse(s['complete'])
            self.assertIsNone(s['S_over_N'])
            self.assertIsNone(s['P'])

    def test_timeout_reconciliation_retains_request_without_resending(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            case_id = 'case-1'
            atomic_json(run / 'campaign.json', {'method': 'dllens', 'source_case_ids': [case_id]})
            atomic_json(run / 'fixtures' / case_id / 'frozen_case.json', {'case_id': case_id, 'source_api': 'torch.abs'})
            request = run / 'cases' / case_id / 'attempt_1/request.json'
            atomic_json(request, {'status': 'dispatched', 'transport': [], 'request': {'messages': []}})
            before = request.read_bytes()
            reconcile(run, case_id, 'Test fixture: observed read timeout')
            result = json.loads((request.parent.parent / 'terminal.json').read_text())
            self.assertEqual(before, request.read_bytes())
            self.assertTrue(result['transport_usage_unknown'])
            self.assertEqual(result['status'], 'generation_transport_timeout')
            self.assertEqual(result['generation_attempts'], 1)
            with self.assertRaises(ValueError): reconcile(run, case_id, 'Never replace a terminal')

    def test_unknown_oracle_audit_does_not_treat_absence_as_disagreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'fixtures' / 'conj').mkdir(parents=True)
            case = run / 'cases' / 'conj'
            atomic_json(case / 'attempt_1/result.json', {
                'execution': {'executable': True},
                'numeric_diagnostic': {'agrees': None, 'reason': 'output_archive_unavailable'}})
            atomic_json(case / 'attempt_2/request.json', {
                'status': 'completed', 'transport': [{}], 'response': {'usage': {'total_tokens': 12}}})
            atomic_json(case / 'terminal.json', {'S_first': 1, 'S': 1, 'source_api': 'torch.conj', 'selected_attempt': 2})
            audit = oracle_availability_audit(run)
            self.assertEqual(audit['affected_cases'], 1)
            self.assertFalse(audit['S_counts_affected'])
            self.assertEqual(audit['feedback_on_unknown_oracle'][0]['extra_known_tokens'], 12)
            self.assertEqual(audit['missing_reference_output_case_ids'], ['conj'])

    def test_tls_interruption_keeps_request_and_does_not_invent_case_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            atomic_json(run / 'campaign.json', {'method': 'mirrorfuzz', 'source_case_ids': ['case']})
            atomic_json(run / 'fixtures/case/frozen_case.json', {'case_id': 'case', 'source_api': 'torch.abs'})
            request = run / 'cases/case/attempt_1/request.json'
            atomic_json(request, {'status': 'dispatched', 'transport': []})
            original = request.read_bytes()
            reconcile(run, 'case', 'Observed worker SSLEOFError', 'worker_tls_eof')
            result = json.loads((request.parent.parent / 'terminal.json').read_text())
            note = json.loads((request.parent.parent / 'transport_reconciliation.json').read_text())
            self.assertEqual(result['status'], 'generation_transport_error')
            self.assertEqual(request.read_bytes(), original)
            self.assertTrue(note['per_request_exception'].startswith('unknown;'))

    def test_portable_evidence_detects_tampering_and_omits_duplicate_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, output = root / 'run', root / 'published'
            atomic_json(run / 'summary.json', {'N': 700, 'completed': 700})
            atomic_json(run / 'cases/case/result.json', {'executable': True})
            atomic_json(run / 'fixtures/case/frozen_case.json', {'not_duplicated': True})
            proof = pack(run, output)
            self.assertEqual(proof['verified_files'], 2)
            manifest = json.loads((output / 'evidence_manifest.json').read_text())
            manifest['files']['run/summary.json']['sha256'] = '0' * 64
            atomic_json(output / 'evidence_manifest.json', manifest)
            with self.assertRaises(ValueError):
                verify(output / 'evidence.tar.gz', output / 'evidence_manifest.json')


if __name__ == '__main__': unittest.main()
