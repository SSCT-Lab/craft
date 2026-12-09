import json
from pathlib import Path
import tempfile
import unittest

from baselines.fixed700_review_finalize import collect, publish, review_digest
from baselines.fixed700_review_evidence import referenced_files
from experiments.code.shared.checkpoints import atomic_json, digest
from experiments.code.shared.intent import CHECKS


class ReviewAggregationTests(unittest.TestCase):
    def setup_material(self, root):
        source = root / 'source.py'
        source.write_text('result = source_operation()\n')
        material = root / 'material.json'
        atomic_json(material, {'evidence_sha256': {str(source): digest(source)}})
        atomic_json(root / 'manifest.json', {'cases': [{
            'review_id': 'review-1', 'case_id': 'case-1', 'method': 'dllens', 'stages': ['first', 'final'],
            'material_path': str(material), 'material_sha256': digest(material),
            'audit': {'review_id': 'review-1', 'case_id': 'case-1', 'audit_required': True, 'executable': True}}]})
        (root / 'REVIEW_PROTOCOL.md').write_text('Test review protocol')
        return source

    def review(self, root, source, who, label):
        checklist = {key: 'pass' if label == 'preserved' else 'uncertain' for key in CHECKS}
        row = {'review_id': 'review-1', 'reviewer': who, 'reviewer_kind': 'independent_agent',
               'label': label, 'checklist': checklist,
               'rationale': 'Test fixture: source evidence is read but not sufficient for a semantic proof.' if label == 'uncertain'
                            else 'Test fixture: complete equivalent operation evidence.',
               'evidence_paths': [str(source)]}
        (root / (who + '.jsonl')).write_text(json.dumps(row) + '\n')

    def test_one_reviewer_cannot_publish_complete_P(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = self.setup_material(root)
            self.review(root, source, 'reviewer_A', 'preserved')
            entries, finalized, progress = collect(root)
            self.assertEqual(progress['unresolved'], 1)
            with self.assertRaises(ValueError): publish(root, entries, finalized, progress)

    def test_agreed_uncertainty_is_not_preservation_and_changed_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = self.setup_material(root)
            for who in ['reviewer_A', 'reviewer_B']: self.review(root, source, who, 'uncertain')
            _, finalized, progress = collect(root)
            self.assertEqual(progress['unresolved'], 0)
            self.assertEqual(finalized[0]['review_status'], 'agreed')
            self.assertFalse(finalized[0]['counts_as_preserved'])
            source.write_text('modified evidence\n')
            with self.assertRaises(ValueError): collect(root)

    def test_self_correction_retains_original_and_rejects_wrong_predecessor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = self.setup_material(root)
            for who in ['reviewer_A', 'reviewer_B']: self.review(root, source, who, 'preserved')
            original = json.loads((root / 'reviewer_A.jsonl').read_text())
            revised = {**original, 'label': 'uncertain', 'checklist': {k: 'uncertain' for k in CHECKS},
                       'revision_reason': 'Additional evidence makes the earlier certainty unwarranted.',
                       'supersedes_review_sha256': review_digest(original)}
            path = root / 'reviewer_A_supplements.jsonl'
            path.write_text(json.dumps(revised) + '\n')
            _, finalized, progress = collect(root)
            self.assertEqual(progress['unresolved'], 1)
            self.assertEqual(finalized[0]['reviewers'][0]['superseded_review'], original)
            revised['supersedes_review_sha256'] = 'wrong'
            path.write_text(json.dumps(revised) + '\n')
            with self.assertRaises(ValueError): collect(root)

    def test_archiving_retains_superseded_evidence_and_rejects_changed_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = self.setup_material(root)
            probe = root / 'probe.json'; probe.write_text('{"result": "observed"}')
            judgment = {'evidence_paths': [str(probe)],
                        'superseded_review': {'evidence_paths': [str(source)]},
                        'additional_evidence_sha256': {str(probe): digest(probe)}}
            self.assertEqual(referenced_files(judgment), {source, probe})
            probe.write_text('{"result": "changed"}')
            with self.assertRaises(ValueError): referenced_files(judgment)


if __name__ == '__main__': unittest.main()
