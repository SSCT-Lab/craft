from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0,str(CODE))
import prepare_full as preparation


class SourcePreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.directory=Path(self.tmp.name)
        self.full=self.directory/'full'
        self.corpus=self.directory/'cases.jsonl'
        self.pilot=self.directory/'pilot.json'
        self.originals=[{'case_id':'c'+str(i),'tf_api':'tf.math.abs','pytorch_api':'torch.abs',
                         'seed':i+100,'seed_index':i,'original_case':{'inputs':{'x':i}},
                         'flat_case':{'api':'tf.math.abs','x':i},'source_preflight':{'status':'not_run'}} for i in range(6)]
        self.corpus.write_text('\n'.join(json.dumps(c) for c in self.originals),encoding='utf-8')
        self.pilot.write_text('[]',encoding='utf-8')
        self.materialized=[];self.preflighted=[]
        self.main_thread=threading.get_ident();self.worker_threads=set()
        self.active=0;self.maximum=0;self.guard=threading.Lock()

    def tearDown(self):self.tmp.cleanup()

    def make_fixture(self,original,directory):
        case=json.loads(json.dumps(original));directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        for field,hashfield in preparation.FIXTURES.items():
            path=directory/(field+'.fixture')
            path.write_text(original['case_id']+':'+field,encoding='utf-8')
            case[field]=str(path);case[hashfield]=preparation.sha256(path)
        case['source_preflight']={'status':'not_run','fixture_materialized':True}
        return case

    def materializer(self,case,output_dir,preflight):
        self.assertEqual(threading.get_ident(),self.main_thread)
        self.assertFalse(preflight)
        self.materialized.append(case['case_id'])
        return self.make_fixture(case,output_dir)

    def preflighter(self,case,timeout):
        self.worker_threads.add(threading.get_ident())
        with self.guard:self.active+=1;self.maximum=max(self.maximum,self.active)
        time.sleep(0.015)
        with self.guard:self.active-=1
        self.preflighted.append(case['case_id'])
        case['source_preflight']={'status':'eligible','timeout_seconds':timeout,'returncode':0}
        return case

    def run_prep(self,**kwargs):
        return preparation.run_preparation(self.full,corpus_path=self.corpus,pilot_path=self.pilot,
             materializer=self.materializer,preflighter=self.preflighter,**kwargs)

    def test_serial_materialization_parallel_source_checks_and_complete_outputs(self):
        result=self.run_prep(limit=None,batch_size=4,workers=3)
        self.assertEqual(result['completed_count'],6)
        self.assertEqual(result['eligible_count'],6)
        self.assertTrue(result['all_sources_dispositioned'])
        self.assertGreater(self.maximum,1)
        self.assertNotIn(self.main_thread,self.worker_threads)
        self.assertEqual(self.materialized,['c'+str(i) for i in range(6)])
        self.assertEqual(len((self.full/'state/events.jsonl').read_text(encoding='utf-8').splitlines()),6)
        cases=json.loads((self.full/'data/all_materialized.json').read_text(encoding='utf-8'))
        self.assertEqual([c['case_id'] for c in cases],self.materialized)

    def test_limit_resume_skips_complete_without_rng_or_preflight_reexecution(self):
        first=self.run_prep(limit=2,batch_size=2)
        self.assertEqual(first['completed_count'],2)
        hashes={p.name:preparation.sha256(p) for p in (self.full/'state/cases').glob('*.json')}
        second=self.run_prep(limit=2,batch_size=2)
        self.assertEqual(second['resumed_completed_cases'],2)
        self.assertEqual(second['completed_count'],4)
        self.assertEqual(self.materialized,['c0','c1','c2','c3'])
        for name,digest in hashes.items():self.assertEqual(preparation.sha256(self.full/'state/cases'/name),digest)

    def test_pilot_is_exactly_reused_without_old_writes(self):
        old_directory=self.directory/'old_pilot'
        pilot_case=self.make_fixture(self.originals[4],old_directory)
        pilot_case['source_preflight']={'status':'eligible','returncode':0,'special_existing_log':'preserve-exactly'}
        self.pilot.write_text(json.dumps([pilot_case]),encoding='utf-8')
        before={p.name:preparation.sha256(p) for p in old_directory.iterdir()}
        result=self.run_prep(limit=0)
        self.assertEqual(result['reused_pilot_case_ids'],['c4'])
        saved=json.loads((self.full/'data/all_materialized.json').read_text(encoding='utf-8'))
        self.assertEqual(saved,[pilot_case])
        self.assertEqual(self.materialized,[]);self.assertEqual(self.preflighted,[])
        self.assertEqual(before,{p.name:preparation.sha256(p) for p in old_directory.iterdir()})

    def test_resume_rejects_corrupted_completed_fixture(self):
        self.run_prep(limit=1)
        record=json.loads((self.full/'state/cases/c0.json').read_text(encoding='utf-8'))
        Path(record['case']['source_code_path']).write_text('changed',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'fixture changed'):self.run_prep(limit=1)
        self.assertEqual(self.materialized,['c0'])

    def test_resume_rejects_source_universe_drift(self):
        self.run_prep(limit=1)
        self.corpus.write_text(self.corpus.read_text(encoding='utf-8')+'\n'+json.dumps(dict(self.originals[0],case_id='new')),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'corpus changed'):self.run_prep(limit=1)

    def test_all_failure_dispositions_saved_and_fixture_gaps_explicit(self):
        def materializer(case,output_dir,preflight):
            if case['case_id']=='c0':
                case['source_preflight']={'status':'fixture_error','message':'source handler unavailable'}
                return case
            return self.materializer(case,output_dir,preflight)
        statuses={'c1':'expected_source_error','c2':'source_failed','c3':'source_timeout'}
        def preflighter(case,timeout):
            case['source_preflight']={'status':statuses.get(case['case_id'],'eligible')}
            return case
        result=preparation.run_preparation(self.full,limit=None,corpus_path=self.corpus,pilot_path=self.pilot,
            materializer=materializer,preflighter=preflighter)
        self.assertEqual(result['completed_count'],6);self.assertEqual(result['eligible_count'],2)
        self.assertEqual(result['fixture_error_count'],1)
        self.assertTrue(result['source_eligibility_has_engineering_limitations'])
        self.assertEqual(result['excluded_count'],4)
        resumed=preparation.run_preparation(self.full,limit=None,corpus_path=self.corpus,pilot_path=self.pilot,
            materializer=lambda *a,**k:self.fail('completed source re-materialized'),preflighter=preflighter)
        self.assertEqual(resumed['completed_count'],6)

    def test_preflight_infrastructure_exception_is_not_fabricated_source_failure(self):
        def broken(case,timeout):raise RuntimeError('worker transport failed')
        with self.assertRaisesRegex(RuntimeError,'worker transport'):
            preparation.run_preparation(self.full,limit=1,corpus_path=self.corpus,pilot_path=self.pilot,
                materializer=self.materializer,preflighter=broken)
        self.assertFalse((self.full/'state/cases/c0.json').exists())
        self.assertFalse((self.full/'state/preparation.lock').exists())
        result=self.run_prep(limit=1)
        self.assertEqual(result['completed_count'],1)

    def test_live_lock_rejected_and_stale_exact_lock_recovered(self):
        path=self.full/'state/preparation.lock';path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'pid':preparation.os.getpid()}),encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError,'active'):self.run_prep(limit=0)
        path.write_text(json.dumps({'pid':-1}),encoding='utf-8')
        self.assertEqual(self.run_prep(limit=0)['completed_count'],0)
        self.assertFalse(path.exists())


if __name__=='__main__':unittest.main()
