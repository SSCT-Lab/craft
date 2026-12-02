from pathlib import Path
import csv
import json
import sys
import tempfile
import unittest

CODE=Path(__file__).resolve().parents[1]/'code'
sys.path.insert(0,str(CODE))
import export_review_batches as tool


class ReviewExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.run=Path(self.tmp.name)/'actual_run';self.run.mkdir()
        self.cases=[];self.cards={};self.audits={};self.records={}
        self.set_cases(2)

    def tearDown(self):self.tmp.cleanup()

    def write(self,path,value):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value),encoding='utf-8');return path

    def set_cases(self,count):
        self.cases=[];self.cards={}
        for index in range(count):
            case={'case_id':f'case{index:03d}','tf_api':'tf.math.abs' if index%2==0 else 'tf.transpose'}
            folder=self.run/'sources'/case['case_id'];folder.mkdir(parents=True,exist_ok=True)
            hashes={}
            for field,hashfield in tool.runner.FIXTURES:
                path=folder/(field+'.fixture');path.write_text(case['case_id']+field,encoding='utf-8')
                case[field]=str(path);case[hashfield]=tool.sha(path);hashes[field]=tool.sha(path)
            self.cases.append(case)
            self.cards[case['case_id']]={'case_id':case['case_id'],'source_api':case['tf_api'],
                'fixture_hashes':hashes,'scope':'Source-only test fixture'}
        self.write(self.run/'campaign.json',{'groups':list(tool.runner.GROUPS),'cases':self.cases})
        self.write(self.run/'source_intent_contracts.json',self.cards)

    def terminal(self,index=0,group=None,*,executable=True,provenance=None):
        group=group or tool.runner.GROUPS[0];case=self.cases[index]
        task=tool.runner.task_dir(self.run,index,group);out=task/'a/001';out.mkdir(parents=True,exist_ok=True)
        selected=out/'selected.py';selected.write_text('# Never executed: review-tool fixture\n',encoding='utf-8')
        execution_dir=out/'exec0';execution_dir.mkdir()
        normalized=execution_dir/'target.py';normalized.write_bytes(selected.read_bytes())
        trace=self.write(execution_dir/'trace.json',{'operations':[]})
        stdout=execution_dir/'stdout.txt';stdout.write_text('fixture',encoding='utf-8')
        stderr=execution_dir/'stderr.txt';stderr.write_text('',encoding='utf-8')
        execution={'executable':executable,'output_dir':str(execution_dir),'target_code_path':str(normalized),
            'trace_path':str(trace),'stdout_path':str(stdout),'stderr_path':str(stderr)}
        metadata=self.write(execution_dir/'execution.json',execution)
        result=self.write(out/'method_result.json',{'status':'completed'})
        record={'case_id':case['case_id'],'group':group,'method':group,'status':'completed',
            'executable':executable,'target_code_path':str(selected),'execution':execution,'method_result_path':str(result)}
        review_id=f'review-{index}-{tool.runner.CODES[group]}'
        audit={'review_id':review_id,'case_id':case['case_id'],'group':group,'method':group,
            'executable':executable,'audit_required':executable,'source_api':case['tf_api'],
            'source_code_path':case['source_code_path'],'target_code_path':str(selected),
            'trace_path':str(trace),'execution_path':str(metadata)}
        record_path=self.write(out/'record.json',record);audit_path=self.write(out/'audit.json',audit)
        extras=[]
        if provenance:
            extras=[provenance[key] for key in ['reviews_path','adjudications_path'] if provenance.get(key)]
        tool.runner.finish_task(task,record_path,audit_path,provenance=provenance,extra_files=extras)
        self.audits[review_id]=audit;self.records[review_id]=record
        return audit

    def decision(self,audit,reviewer='agent_a',label='preserved'):
        checks={check:'pass' for check in tool.CHECKS};checks['property_assertions']='not_applicable'
        if label=='changed':checks['parameters']='fail'
        return {'review_id':audit['review_id'],'reviewer':reviewer,'reviewer_kind':'independent_agent',
                'label':label,'checklist':checks,'rationale':'Independent fixture evidence review, supplied by test author.',
                'evidence_paths':[audit[key] for key in ['source_code_path','target_code_path','trace_path']]}

    def csv_reviews(self,path,reviews,custom=False):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        columns=list(tool.REVIEW_FIELDS)+(['verifier_note'] if custom else [])
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            for review in reviews:
                row={key:review[key] for key in ['review_id','reviewer','reviewer_kind','label','rationale']}
                row.update(review['checklist']);row['evidence_paths_json']=json.dumps(review['evidence_paths'])
                if custom:row['verifier_note']='keep this original verifier metadata'
                writer.writerow(row)

    def test_exports_unpaired_executable_only_with_full_group_identity_and_no_labels(self):
        audit=self.terminal(0);self.terminal(1,executable=False)
        manifest=tool.export_batches(self.run)
        self.assertEqual(manifest['pending_executable_review_count'],1)
        bundle=tool.read(manifest['bundles'][0]['bundle_path'])
        row=bundle['entries'][0]
        self.assertEqual(row['group'],tool.runner.GROUPS[0])
        self.assertEqual(len(row['source']['four_fixtures']),4)
        roles={item['role'] for item in row['target_evidence']}
        self.assertIn('actual_selected_target',roles);self.assertIn('execution_normalized_target_copy',roles)
        self.assertIn('actual_execution_stdout',roles)
        template=tool.read(manifest['bundles'][0]['template_path'])[0]
        self.assertIsNone(template['label']);self.assertTrue(all(v is None for v in template['checklist'].values()))
        self.assertFalse(manifest['verifier']['target_programs_executed'])
        self.assertEqual(row['review_id'],audit['review_id'])

    def test_case_batches_are_stable_at_fifty_and_subgrouped_by_source_api(self):
        self.set_cases(51);self.terminal(0);self.terminal(49);self.terminal(50)
        manifest=tool.export_batches(self.run)
        self.assertEqual({b['batch_index'] for b in manifest['bundles']},{0,1})
        self.assertEqual(len(manifest['bundles']),3)
        for item in manifest['bundles']:
            bundle=tool.read(item['bundle_path'])
            self.assertEqual({r['source_api'] for r in bundle['entries']},{item['source_api']})

    def test_completed_p1_reference_reviews_are_not_duplicated(self):
        audit=self.terminal(0)
        csv_path=self.run/'p1/reviews.csv'
        self.csv_reviews(csv_path,[self.decision(audit,'p1_a'),self.decision(audit,'p1_b')])
        task=tool.runner.task_dir(self.run,0,tool.runner.GROUPS[0]);terminal=tool.read(task/'terminal.json')
        tool.runner.finish_task(task,terminal['record_path'],terminal['audit_path'],
            provenance={'kind':'p1_reference','reviews_path':str(csv_path)},extra_files=[csv_path])
        manifest=tool.export_batches(self.run)
        self.assertEqual(manifest['pending_executable_review_count'],0)
        self.assertEqual(manifest['completed_reused_p1_review_ids_skipped'],[audit['review_id']])
        result=tool.merge_reviews(self.run,[self.decision(audit,'p1_a')])
        self.assertEqual(result['added'],0);self.assertFalse((self.run/'reviews.csv').exists())

    def test_merge_is_idempotent_rejects_conflict_and_preserves_custom_metadata(self):
        audit=self.terminal();initial=self.decision(audit,'agent_a')
        self.csv_reviews(self.run/'reviews.csv',[initial],custom=True)
        verifier=self.write(self.run/'reviews_verifier_metadata.json',{'old':'retain byte for byte'})
        verifier_bytes=verifier.read_bytes()
        later=self.decision(audit,'agent_b');later['verifier_metadata']={'human_checked':True}
        result=tool.merge_reviews(self.run,[later]);self.assertEqual(result['added'],1)
        saved=(self.run/'reviews.csv').read_bytes()
        second=tool.merge_reviews(self.run,[later]);self.assertEqual(second['idempotent'],1)
        self.assertEqual((self.run/'reviews.csv').read_bytes(),saved)
        with (self.run/'reviews.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        self.assertEqual(rows[0]['verifier_note'],'keep this original verifier metadata')
        self.assertEqual(json.loads(rows[1]['review_metadata_json'])['verifier_metadata'],{'human_checked':True})
        self.assertEqual(verifier.read_bytes(),verifier_bytes)
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            tool.merge_reviews(self.run,[self.decision(audit,'agent_b','changed')])
        self.assertEqual((self.run/'reviews.csv').read_bytes(),saved)
        self.assertEqual(len(list((self.run/'review_imports/archive').glob('*.csv'))),1)

    def test_invalid_missing_evidence_unknown_or_nonexecutable_decisions_rejected(self):
        audit=self.terminal();decision=self.decision(audit)
        decision['checklist']['parameters']='uncertain'
        with self.assertRaisesRegex(ValueError,'Preserved'):tool.merge_reviews(self.run,[decision])
        decision=self.decision(audit);decision['evidence_paths']=decision['evidence_paths'][1:]
        with self.assertRaisesRegex(ValueError,'source program'):tool.merge_reviews(self.run,[decision])
        decision=self.decision(audit);decision['review_id']='unknown'
        with self.assertRaisesRegex(ValueError,'actual terminal'):tool.merge_reviews(self.run,[decision])
        non=self.terminal(1,executable=False)
        with self.assertRaisesRegex(ValueError,'non-executable'):tool.merge_reviews(self.run,[self.decision(non)])
        self.assertFalse((self.run/'reviews.csv').exists())

    def test_disagreement_exported_without_prior_labels_then_third_review_adjudicates(self):
        audit=self.terminal()
        tool.merge_reviews(self.run,[self.decision(audit,'agent_a'),self.decision(audit,'agent_b','changed')])
        manifest=tool.export_batches(self.run)
        row=tool.read(manifest['bundles'][0]['bundle_path'])['entries'][0]
        self.assertEqual(row['review_status'],'disagreement')
        self.assertNotIn('label',row);self.assertNotIn('reviewers',row)
        with self.assertRaisesRegex(ValueError,'distinct'):
            tool.merge_reviews(self.run,[self.decision(audit,'agent_a')],adjudication=True)
        result=tool.merge_reviews(self.run,[self.decision(audit,'third_reviewer','changed')],adjudication=True)
        self.assertEqual(result['added'],1)
        self.assertEqual(tool.export_batches(self.run)['pending_executable_review_count'],0)

    def test_bundle_bound_decision_detects_hash_tampering(self):
        audit=self.terminal();manifest=tool.export_batches(self.run)
        template=tool.read(manifest['bundles'][0]['template_path'])[0]
        decision={**template,**self.decision(audit)}
        bundle=Path(decision['evidence_bundle_path']);bundle.write_text(bundle.read_text(encoding='utf-8')+'\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'bundle hash'):tool.merge_reviews(self.run,[decision])

    def test_export_is_immutable_idempotent_and_rejects_fixture_change(self):
        self.terminal();first=tool.export_batches(self.run);again=tool.export_batches(self.run)
        self.assertEqual(first['snapshot_id'],again['snapshot_id'])
        source=Path(self.cases[0]['source_code_path']);source.write_text('tampered',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'frozen intent card'):tool.export_batches(self.run)

    def test_same_api_different_group_targets_remain_distinct(self):
        for group in tool.runner.GROUPS:self.terminal(0,group)
        manifest=tool.export_batches(self.run)
        self.assertEqual(manifest['pending_executable_review_count'],3)
        rows=tool.read(manifest['bundles'][0]['bundle_path'])['entries']
        self.assertEqual({r['group'] for r in rows},set(tool.runner.GROUPS))
        self.assertEqual(len({r['review_id'] for r in rows}),3)

    def test_identical_duplicates_inside_one_import_are_idempotent(self):
        audit=self.terminal();decision=self.decision(audit)
        result=tool.merge_reviews(self.run,[decision,dict(decision)])
        self.assertEqual(result['added'],1);self.assertEqual(result['idempotent'],1)
        before=(self.run/'reviews.csv').read_bytes()
        different=self.decision(audit,'new_agent','changed')
        with self.assertRaisesRegex(ValueError,'Conflicting duplicate'):
            tool.merge_reviews(self.run,[self.decision(audit,'new_agent'),different])
        self.assertEqual((self.run/'reviews.csv').read_bytes(),before)


if __name__=='__main__':unittest.main()
