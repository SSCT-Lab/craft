"""Interruption, replay and hash tests; no real source/target framework is run."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from checkpoint_store import Store,atomic_json,digest,load,worker_lock
from run_full import Campaign,fingerprint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.out=self.root/'run'
        self.case=self.make_case('synthetic-1')
        self.pair={'reference':{'name':'torch.neg','kind':'function','parameters':[{'name':'input','type':'Tensor'}]},
                   'target_api':'torch.neg','canonical_parameter_alignment':{'input':'x'}}
        self.mapping={'tf.synthetic':[self.pair]}
        self.config={'method_python':'not-invoked','execution_timeout_seconds':1}
        self.manifest={'method_lock':{},'batch_size':1,'heartbeat_seconds':60}
        self.calls=[]

    def make_case(self,cid):
        p=self.root/cid;p.mkdir()
        fixtures={'inputs_path':('frozen_inputs.npz',b'not loaded'),
                  'frozen_case_path':('frozen_case.json',json.dumps({'x':{'__ndarray__':'x','declared_dtype':'float32'}}).encode()),
                  'source_code_path':('source.py',b"raise RuntimeError('must never execute this fixture')\n"),
                  'source_inputs_path':('source.npz',b'not loaded')}
        c={'case_id':cid,'tf_api':'tf.synthetic','seed':1,'original_case':{'description':'synthetic'},'source_preflight':{'status':'eligible'}}
        hashes={'inputs_path':'inputs_sha256','frozen_case_path':'frozen_case_sha256','source_code_path':'source_sha256','source_inputs_path':'source_inputs_sha256'}
        for key,(name,body) in fixtures.items():
            path=p/name;path.write_bytes(body);c[key]=str(path);c[hashes[key]]=digest(path)
        return c

    def executor(self,code,out,**kwargs):
        self.calls.append(str(out));out=Path(out);out.mkdir(parents=True)
        (out/'target.py').write_text(code,encoding='utf-8')
        atomic_json(out/'trace.json',{'operations':[],'expected_api_calls':[],'torch_operation_count':1})
        for name in ['stdout.txt','stderr.txt']:(out/name).write_text('')
        result={'executable':True,'runtime_ok':True,'reason':'executable','code_sha256':hashlib.sha256(code.encode()).hexdigest(),
                'target_code_path':str(out/'target.py'),'trace_path':str(out/'trace.json'),'stdout_path':str(out/'stdout.txt'),
                'stderr_path':str(out/'stderr.txt'),'output_dir':str(out),'expected_api':kwargs.get('expected_api')}
        atomic_json(out/'execution.json',result)
        return result

    def campaign(self,cases=None,executor=None):
        return Campaign(self.root,self.out,cases or [self.case],self.mapping,self.config,self.manifest,executor=executor or self.executor)

    def test_complete_terminal_is_never_executed_twice(self):
        a=self.campaign();a.process(self.case)
        self.campaign().process(self.case)
        self.assertEqual(len(self.calls),1)
        self.assertTrue(load(self.out/'tasks/synthetic-1/terminal.json')['record']['terminal'])

    def test_recover_execution_finished_before_terminal_commit(self):
        def interrupted(code,out,**kwargs):
            self.executor(code,out,**kwargs)
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.campaign(executor=interrupted).process(self.case)
        self.campaign().process(self.case)
        self.assertEqual(len(self.calls),1)
        row=load(self.out/'tasks/synthetic-1/terminal.json')
        self.assertTrue(row['record']['execution_recovered'])

    def test_retry_only_incomplete_case_and_keep_partial_logs(self):
        second=self.make_case('synthetic-2');cases=[self.case,second]
        a=self.campaign(cases);a.process(self.case)
        def interrupted(code,out,**kwargs):
            out=Path(out);out.mkdir(parents=True);(out/'stderr.txt').write_text('partial evidence')
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.campaign(cases,interrupted).process(second)
        b=self.campaign(cases);b.process(self.case);b.process(second)
        self.assertEqual(len(self.calls),2)
        self.assertEqual((self.out/'tasks/synthetic-2/attempts/0001/execution/stderr.txt').read_text(),'partial evidence')
        self.assertTrue((self.out/'tasks/synthetic-2/attempts/0002/execution/execution.json').exists())

    def test_mapping_change_and_evidence_tamper_are_rejected(self):
        self.campaign().process(self.case)
        changed=json.loads(json.dumps(self.mapping));changed['tf.synthetic'][0]['target_api']='torch.abs'
        with self.assertRaises(ValueError):Campaign(self.root,self.out,[self.case],changed,self.config,self.manifest,executor=self.executor)
        (self.out/'tasks/synthetic-1/attempts/0001/execution/target.py').write_text('tampered')
        with self.assertRaises(ValueError):self.campaign()

    def test_pending_is_not_failure_or_zero_intent(self):
        second=self.make_case('synthetic-2');c=self.campaign([self.case,second]);c.process(self.case)
        p=c.progress();self.assertEqual(p['completed'],1);self.assertEqual(p['pending_cases'],1)
        self.assertIsNone(p['migration_success_rate']);self.assertIsNone(p['P'])
        self.assertEqual(p['intent_reviews_pending'],1)

    def test_batches_resume_without_repeating_completed_batch(self):
        second=self.make_case('synthetic-2');cases=[self.case,second]
        self.campaign(cases).run(max_batches=1)
        self.assertEqual(len(self.calls),1)
        self.campaign(cases).run()
        self.assertEqual(len(self.calls),2)
        self.assertEqual(load(self.out/'progress.json')['completed'],2)
        self.assertTrue((self.out/'batches/batch_001.json').exists())
        self.assertTrue((self.out/'batches/batch_002.json').exists())

    def test_kernel_worker_lock_releases_after_exit(self):
        with worker_lock(self.out):
            with self.assertRaises(RuntimeError):
                with worker_lock(self.out):pass
        with worker_lock(self.out):pass

    def test_torn_last_event_does_not_corrupt_terminal_records(self):
        s=Store(self.out);(self.out/'events.jsonl').write_text('{"unfinished":')
        s.event('resumed')
        lines=(self.out/'events.jsonl').read_text().splitlines()
        self.assertEqual(json.loads(lines[-1])['event'],'resumed')

    def test_final_intent_overlay_does_not_mutate_execution_checkpoint(self):
        c=self.campaign();c.process(self.case)
        path=self.out/'tasks/synthetic-1/terminal.json';before=path.read_bytes()
        audit=load(path)['audit'];audit.update(review_status='agreed',label='preserved',counts_as_preserved=True,reviewers=[{'reviewer':'A'},{'reviewer':'B'}])
        atomic_json(self.out/'audits_finalized.json',[audit])
        self.assertEqual(c.progress()['P'],1)
        self.assertEqual(path.read_bytes(),before)

if __name__=='__main__':unittest.main()
