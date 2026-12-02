"""Protocol tests do not run either method or any dataset fixture."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from run_experiment import check_authorization, run_campaign, summarize, GateError
from intent import summarize_metrics


class ProtocolTests(unittest.TestCase):
    def test_explicit_preparation_stop_precedes_any_method_import_or_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'configs').mkdir()
            (root/'configs/authorization.json').write_text(json.dumps({'pilot':{'approved':False},'full':{'approved':False}}))
            for phase in ['pilot','full']:
                with self.assertRaises(GateError): run_campaign(phase,'never_started',root)
            self.assertFalse((root/'results').exists())

    def test_same_denominator_and_fuzz_descendants_cannot_fill_missing_original(self):
        rows=[{'method':'craft','case_id':'a','executable':True},
              {'method':'tensorscope','case_id':'a-fuzz','executable':True}]
        with self.assertRaises(ValueError):summarize_metrics(rows,[],expected_case_ids=['a'])

    def test_runtime_success_and_pending_intent_are_distinct(self):
        rows=[{'method':m,'case_id':'a','executable':True} for m in ['craft','tensorscope']]
        result=summarize_metrics(rows,[],expected_case_ids=['a'])
        self.assertEqual(result['tensorscope']['S'],1)
        self.assertFalse(result['tensorscope']['intent_review_complete'])

    def test_duplicate_original_never_increases_count(self):
        rows=[{'method':'tensorscope','case_id':'a','executable':True}]*2
        with self.assertRaises(ValueError):summarize_metrics(rows,[])

    def test_missing_baseline_records_cannot_publish_completed_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); out=root/'results/synthetic';out.mkdir(parents=True)
            (out/'campaign.json').write_text(json.dumps({'case_ids':['a']}))
            (out/'records.json').write_text('[]')
            (out/'audits.json').write_text('[]')
            with patch('run_experiment.validate_reuse',return_value={'valid':True}):
                with self.assertRaises(GateError):summarize(out,root)
            self.assertFalse((out/'summary.json').exists())
