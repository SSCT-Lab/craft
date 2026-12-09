"""A policy revision must fail closed before it can alter scientific labels."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from baselines import output_policy_review as review
from experiments.code.shared.intent import CHECKS


class RevisionGuards(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.patch = patch.object(review, 'DIRECTORY', self.directory)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        root_patch = patch.object(review, 'ROOT', self.directory)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.protocol = self.directory / 'REVIEW_PROTOCOL.md'
        self.protocol.write_text('frozen policy')
        self.evidence = self.directory / 'native.py'
        self.evidence.write_text('native_evidence')
        material = self.directory / 'material.json'
        self.write(material, {'evidence_sha256': {str(self.evidence): self.sha(self.evidence)}})
        self.audit = {'review_id': 'program1', 'case_id': 'case1', 'audit_required': True,
                      'executable': True, 'label': 'uncertain'}
        self.entry = {'cohort': 'fixed700', 'review_id': 'program1', 'case_id': 'case1',
                      'method': 'gandalf', 'stages': ['final'], 'audit': self.audit,
                      'material_path': str(material), 'material_sha256': self.sha(material)}
        self.manifest = {'policy_id': review.POLICY, 'protocol_sha256': self.sha(self.protocol),
                         'base_sources': {}, 'cases': [self.entry]}
        self.write(self.directory / 'manifest.json', self.manifest)
        self.reviews = {}
        for name in ['reviewer_A', 'reviewer_B']:
            self.reviews[name] = {'review_id': 'program1', 'reviewer': name,
                                 'reviewer_kind': 'independent_agent', 'output_policy_id': review.POLICY,
                                 'label': 'preserved', 'checklist': {k: 'pass' for k in CHECKS},
                                 'rationale': 'Verified native computation and recorded output conversion.',
                                 'evidence_paths': [str(self.evidence)]}
            self.write_review(name)

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def write(path, obj):
        path.write_text(json.dumps(obj))

    def write_review(self, name):
        (self.directory / (name + '.jsonl')).write_text(json.dumps(self.reviews[name]) + '\n')

    def test_missing_independent_review_is_rejected(self):
        (self.directory / 'reviewer_B.jsonl').unlink()
        with self.assertRaisesRegex(ValueError, 'exact candidate set'):
            review.collect_revision()

    def test_changed_policy_is_rejected(self):
        self.protocol.write_text('changed after reviewer assignment')
        with self.assertRaisesRegex(ValueError, 'policy changed'):
            review.collect_revision()

    def test_changed_native_evidence_is_rejected(self):
        self.evidence.write_text('replacement result')
        with self.assertRaisesRegex(ValueError, 'original execution evidence'):
            review.collect_revision()

    def test_wrong_reviewer_identity_is_rejected(self):
        self.reviews['reviewer_B']['reviewer'] = 'reviewer_A'
        self.write_review('reviewer_B')
        with self.assertRaisesRegex(ValueError, 'reviewer identity'):
            review.collect_revision()

    def test_disagreement_cannot_be_published(self):
        r = self.reviews['reviewer_B']
        r['label'] = 'uncertain'
        r['checklist']['tensor_data_and_structure'] = 'uncertain'
        self.write_review('reviewer_B')
        with self.assertRaisesRegex(ValueError, 'disagreements'):
            review.collect_revision()

    def test_overlay_retains_original_and_unselected_programs(self):
        base = {k: v for k, v in self.entry.items() if k != 'cohort'}
        old = {**self.audit, 'review_status': 'agreed', 'counts_as_preserved': False}
        other = {**old, 'review_id': 'untouched', 'case_id': 'case2'}
        before = copy.deepcopy([old, other])
        result, progress = review.overlay('fixed700', [base], [old, other], {})
        self.assertTrue(result[0]['counts_as_preserved'])
        self.assertEqual(result[0]['previous_review'], before[0])
        self.assertEqual(result[1], before[1])
        self.assertEqual([old, other], before)
        self.assertEqual(progress['output_policy_revision']['cohort_programs'], 1)


if __name__ == '__main__':
    unittest.main()
