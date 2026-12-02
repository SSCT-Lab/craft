"""Durability/resume tests and one independent synthetic end-to-end fixture."""
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('full_runner_tested',ROOT/'tools/full_tensorscope.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)


class CheckpointTests(unittest.TestCase):
    def directory(self):
        return Path(tempfile.mkdtemp(prefix='checkpoint_',dir=ROOT/'results/verification'))

    def test_checkpoint_integrity_detects_changed_artifact(self):
        d=self.directory();artifact=d/'proof.txt';artifact.write_text('actual evidence')
        cp={'committed':True,'execution_spec_sha256':'spec','artifact_hashes':{str(artifact):M.sha(artifact)}}
        M.atomic_json(d/'cp.json',cp)
        M.verify_checkpoint(d/'cp.json','spec')
        artifact.write_text('changed')
        with self.assertRaises(ValueError):M.verify_checkpoint(d/'cp.json','spec')

    def test_completed_failure_is_not_executed_again(self):
        d=self.directory();cid='synthetic-completed-failure'
        M.atomic_json(d/'checkpoints'/f'{cid}.json',{'committed':True,'execution_spec_sha256':'spec','artifact_hashes':{},'executable':False})
        with patch.object(M,'verify_run',return_value={'execution_spec_sha256':'spec'}),patch.object(M.subprocess,'Popen',side_effect=AssertionError('must not execute')) as start:
            M.case_worker(d,cid)
            start.assert_not_called()

    def test_constraint_rejection_without_success_fingerprint_is_committed(self):
        d=self.directory();cid='reject-test'
        M.atomic_json(d/'campaign.json',{'execution_spec_sha256':'spec'})
        artifacts=d/'cases'/cid/'method_attempt_001'/'artifacts'/cid
        artifacts.mkdir(parents=True)
        (artifacts/'counterpart.onnx').write_bytes(b'converted-model-evidence')
        M.atomic_json(artifacts/'counterpart.json',{'constraint_status':'unsat'})
        case={'case_id':cid,'source_preflight':{'status':'eligible'}}
        record={'executable':False,'status':'joint_constraints_reject_frozen_seed',
                'counterpart_graph_path':str(artifacts/'counterpart.json')}
        audit={'label':'not_applicable','review_status':'not_required'}
        M.checkpoint(d,case,record,audit,{'source':'synthetic'})
        cp=M.verify_checkpoint(d/'checkpoints'/f'{cid}.json','spec')
        self.assertFalse(cp['executable'])
        self.assertEqual(cp['method_status'],'joint_constraints_reject_frozen_seed')
        self.assertEqual(cp['artifact_hashes'][str(artifacts/'counterpart.onnx')],
                         M.sha(artifacts/'counterpart.onnx'))
        (artifacts/'counterpart.onnx').write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            M.verify_checkpoint(d/'checkpoints'/f'{cid}.json','spec')
        record['onnx_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'Converted model changed'):
            M.checkpoint(d,case,record,audit,{'source':'synthetic'})

    def test_interrupted_attempt_kept_and_numbered(self):
        d=self.directory();first=M.next_attempt(d,'method_attempt');(first/'partial.txt').write_text('keep me')
        second=M.next_attempt(d,'method_attempt')
        self.assertNotEqual(first,second);self.assertEqual((first/'partial.txt').read_text(),'keep me')

    def test_torn_event_line_does_not_destroy_next_event(self):
        d=self.directory();(d/'events.jsonl').write_bytes(b'{"partial":')
        M.event(d,'resumed',case_id='a')
        lines=(d/'events.jsonl').read_text().splitlines()
        self.assertEqual(json.loads(lines[-1])['event'],'resumed')
        self.assertTrue(json.loads(lines[-1])['previous_partial_line_retained'])

    def test_lock_is_exclusive_and_released(self):
        d=self.directory()
        with M.FileLock(d/'lock'):
            self.assertTrue(M.lock_busy(d/'lock'))
        self.assertFalse(M.lock_busy(d/'lock'))

    def test_pending_intent_never_becomes_final_zero(self):
        d=self.directory()
        M.atomic_json(d/'campaign.json',{'run_name':'synthetic','universe_count':2,'batch_size':50,'batch_count':1})
        base={'state':'eligible_completed','source_eligible':True,'executable':True,'origin':'new_execution'}
        rows={'a':{**base,'counts_as_preserved':True,'intent_review_status':'agreed'},
              'b':{**base,'counts_as_preserved':False,'intent_review_status':'pending'}}
        p=M.refresh(d,status='test',rows=rows)
        self.assertEqual(p['P_confirmed_so_far'],1);self.assertEqual(p['P_reviews_pending'],1)
        self.assertIsNone(p['P_final'])

    def test_pilot_import_recovers_missing_commit_without_execution(self):
        d=self.directory()
        shutil.copy2(ROOT/'data/all_cases.source_only.jsonl',d/'universe.source_only.jsonl')
        M.atomic_json(d/'campaign.json',{'execution_spec_sha256':'reuse-spec'})
        with patch.object(M.subprocess,'Popen',side_effect=AssertionError('must not rerun pilot')):
            M.reuse_pilot(d)
            before={p.name:M.sha(p) for p in (d/'checkpoints').glob('*.json')}
            self.assertEqual(len(before),12)
            missing=next((d/'checkpoints').glob('*.json'))
            missing.rename(missing.with_suffix('.interrupted-copy'))
            M.reuse_pilot(d)
            after={p.name:M.sha(p) for p in (d/'checkpoints').glob('*.json')}
            self.assertEqual(set(before),set(after))
            for name in before:
                if name!=missing.name:self.assertEqual(before[name],after[name])
            records=[M.verify_checkpoint(p,'reuse-spec') for p in (d/'checkpoints').glob('*.json')]
            self.assertEqual(sum(r['executable'] for r in records),10)
            self.assertEqual(sum(r['counts_as_preserved'] for r in records),10)


class SyntheticFullPipelineTests(unittest.TestCase):
    def test_source_preparation_method_and_resume_without_reexecution(self):
        name='verification_full_synthetic_'+uuid.uuid4().hex[:10]
        run=ROOT/'results'/name;run.mkdir()
        support=run/'source_support';(support/'snapshots').mkdir(parents=True)
        prior=ROOT.parents[1]/'craft_vs_crossprobe/tensorflow2pytorch'
        shutil.copy2(prior/'code/prepare_data.py',support/'prepare_data.py')
        shutil.copy2(prior/'data/snapshots/llm_enhanced_compare.py',support/'snapshots/llm_enhanced_compare.py')
        cid='synthetic-full-pipeline'
        original={'description':'Synthetic abs float64 fixture','inputs':{'x':{'shape':[2,3],'dtype':'float64'}}}
        case={'case_id':cid,'tf_api':'tf.math.abs','seed_index':0,'seed':17,'original_case':original,
              'flat_case':{**original['inputs'],'api':'tf.math.abs'},'source_file':'synthetic','category':'synthetic',
              'source_preflight':{'status':'pending'}}
        (run/'universe.source_only.jsonl').write_text(json.dumps(case)+'\n',encoding='utf-8')
        protocol=M.read(ROOT/'configs/protocol.json')
        m={'run_name':name,'execution_spec_sha256':'synthetic-spec','python':sys.executable,'protocol':protocol,
           'runtime':M.read(ROOT/'configs/runtime.json'),'method_code_lock':M.method_lock(),
           'controller_sha256':M.sha(ROOT/'tools/full_tensorscope.py'),'universe_sha256':M.sha(run/'universe.source_only.jsonl'),
           'support_hashes':M.artifact_hashes([support/'prepare_data.py',support/'snapshots/llm_enhanced_compare.py']),
           'source_worker_timeout_seconds':180}
        M.atomic_json(run/'campaign.json',m)
        args=[sys.executable,'-B','-X','utf8',str(ROOT/'tools/full_tensorscope.py'),'_case','--run-name',name,'--case-id',cid]
        result=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',
                              env=M.child_environment(17,{'PYTHONDONTWRITEBYTECODE':'1'}),timeout=240)
        self.assertEqual(result.returncode,0,result.stdout)
        path=run/'checkpoints'/f'{cid}.json';cp=M.verify_checkpoint(path,'synthetic-spec')
        self.assertTrue(cp['source_eligible']);self.assertTrue(cp['executable'])
        case_materialized=M.read(cp['source_case_path'])
        self.assertIn('semantic_pairing',case_materialized)
        before=M.sha(path)
        # Resume an already-completed original task: no new source/target run.
        second=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',timeout=30)
        self.assertEqual(second.returncode,0,second.stdout);self.assertEqual(M.sha(path),before)
        self.assertEqual(len(list((run/'cases'/cid).glob('method_attempt_*'))),1)


if __name__=='__main__':unittest.main()
