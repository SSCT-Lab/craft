"""No-cost checks of evidence reuse, response caching and review finalization."""
from pathlib import Path
import importlib.util
import io
import json
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

ROOT=Path(__file__).resolve().parents[2]
S=importlib.util.spec_from_file_location('full_review_tested',ROOT/'tools/full_intent_review.py')
M=importlib.util.module_from_spec(S);S.loader.exec_module(M)


class FullReviewTests(unittest.TestCase):
    def directory(self):
        return Path(tempfile.mkdtemp(prefix='ir_',dir=ROOT/'results/verification'))

    def packet(self,d):
        proof=d/'source.txt';proof.write_text('source evidence')
        return {'case_id':'test-case','review_id':'test-review','packet_sha256':'packet',
                'evidence_paths':{'source_program':str(proof)},'evidence':{'source_program':'x.abs()'},
                'checks':list(M.Q.CHECKS)}

    def review(self,p,session,label):
        checks={k:'pass' for k in M.Q.CHECKS}
        if label=='uncertain':checks['parameters']='uncertain'
        if label=='changed':checks['parameters']='fail'
        return M.Q.parsed_review(json.dumps({'label':label,'checklist':checks,
            'rationale':'Source parameter evidence compared explicitly.','evidence_keys':['source_program']}),p,session)

    def test_valid_uncertain_response_is_cached_without_retry(self):
        d=self.directory();p=self.packet(d)
        content={'label':'uncertain','checklist':{k:'uncertain' for k in M.Q.CHECKS},
                 'rationale':'Required parameter evidence is unavailable.','evidence_keys':['source_program']}
        body={'model':M.Q.MODEL,'choices':[{'message':{'content':json.dumps(content)}}],
              'usage':{'total_tokens':100}}
        with patch.object(M.Q.urllib.request,'urlopen',return_value=io.BytesIO(json.dumps(body).encode())) as http:
            first=M.request_session(d,p,'A','unit-token')
            second=M.request_session(d,p,'A','unit-token')
        self.assertEqual(first,second);self.assertEqual(first['label'],'uncertain');self.assertEqual(http.call_count,1)
        self.assertNotIn('unit-token',(next((d/'sessions').rglob('attempt_*.json'))).read_text())

    def test_failed_transport_attempt_budget_survives_resume(self):
        d=self.directory();p=self.packet(d)
        with patch.object(M.Q.urllib.request,'urlopen',side_effect=urllib.error.URLError('offline')) as http,patch.object(M.time,'sleep'):
            with self.assertRaises(M.Q.AuditError):M.request_session(d,p,'A','unit-token')
            self.assertEqual(http.call_count,M.MAX_ACCOUNTED_ATTEMPTS)
            with self.assertRaises(M.Q.AuditError):M.request_session(d,p,'A','unit-token')
            self.assertEqual(http.call_count,M.MAX_ACCOUNTED_ATTEMPTS)

    def test_rate_gate_waits_for_rolling_budget(self):
        current=[0.0];sleeps=[]
        def sleep(n):sleeps.append(n);current[0]+=n
        gate=M.RequestGate(budget=10000,clock=lambda:current[0],sleeper=sleep)
        p=self.packet(self.directory())
        with patch.object(gate,'cost',return_value=8000):
            gate.before(p,'A');gate.before(p,'B')
        self.assertGreaterEqual(current[0],61)
        self.assertTrue(sleeps)

    def test_429_creates_global_cooldown_without_real_sleep(self):
        current=[0.0]
        gate=M.RequestGate(budget=800000,clock=lambda:current[0],sleeper=lambda n:current.__setitem__(0,current[0]+n))
        gate.throttled();self.assertEqual(gate.budget,560000)
        gate.before(self.packet(self.directory()),'A')
        self.assertGreaterEqual(current[0],65)

    def test_transport_timeout_does_not_modify_the_request(self):
        request=object()
        with patch.object(M,'_original_urlopen',return_value='response') as http:
            self.assertEqual(M.long_context_transport(request,timeout=90),'response')
        http.assert_called_once_with(request,timeout=300)

    def test_disagreement_receives_stateless_c_and_uncertainty_does_not_count(self):
        d=self.directory();p=self.packet(d);directory=d/'intent_review';cid=p['case_id']
        M.save(directory/'packets'/f'{cid}.json',p)
        audit_path=d/'execution_audit.json'
        M.save(audit_path,{'review_id':p['review_id'],'case_id':cid,'method':'tensorscope',
                          'audit_required':True,'executable':True,'review_status':'pending'})
        M.save(d/'checkpoints'/f'{cid}.json',{'audit_path':str(audit_path)})
        before=M.F.sha(d/'checkpoints'/f'{cid}.json')
        labels={'A':'preserved','B':'changed','C':'uncertain'};calls=[]
        def fake(directory,packet,session,key):
            self.assertEqual(packet,p);calls.append(session)
            return self.review(packet,session,labels[session])
        with patch.object(M,'request_session',side_effect=fake):row=M.review_case(d,cid,'unit-token')
        self.assertEqual(calls,['A','B','C']);self.assertEqual(row['review_status'],'adjudicated')
        self.assertEqual(row['label'],'uncertain');self.assertFalse(row['counts_as_preserved'])
        self.assertEqual(before,M.F.sha(d/'checkpoints'/f'{cid}.json'))
        M.save(directory/'manifest.json',{'case_ids':[cid],'packet_sha256':{cid:'packet'}})
        self.assertEqual(set(M.verified_completions(d)),{cid})
        Path(row['audit_path']).write_text('{}')
        with self.assertRaises(ValueError):M.verified_completions(d)

    def test_agreement_does_not_make_a_third_request(self):
        d=self.directory();p=self.packet(d);cid=p['case_id']
        M.save(d/'intent_review/packets'/f'{cid}.json',p)
        M.save(d/'a.json',{'review_id':p['review_id'],'audit_required':True,'executable':True})
        M.save(d/'checkpoints'/f'{cid}.json',{'audit_path':str(d/'a.json')})
        with patch.object(M,'request_session',side_effect=lambda x,p,s,k:self.review(p,s,'preserved')) as request:
            row=M.review_case(d,cid,'unit-token')
        self.assertEqual(request.call_count,2);self.assertTrue(row['counts_as_preserved'])

    def test_pending_review_never_publishes_final_p(self):
        d=self.directory();directory=d/'intent_review'
        M.save(directory/'manifest.json',{'run_name':'synthetic','N':3,'S':2,'pilot_P':1,'case_ids':['new'],
                                        'batch_plans':[['new']],'reviewer_limitation':'model-only'})
        M.save(directory/'execution_progress.frozen.json',{'source_excluded':0})
        progress=M.refresh(d,{},status='test')
        self.assertIsNone(progress['P_final']);self.assertEqual(progress['new_reviews_pending'],1)

    def test_packet_uses_actual_full_run_artifact_paths_without_execution(self):
        run=ROOT/'results/full_tensorscope_v1_20261117'
        row=M.F.read(run/'checkpoints/tfpt-0071c8ecc9a99333.json')
        with patch.object(M.F.subprocess,'Popen',side_effect=AssertionError('must not execute')):
            p=M.packet_for(row)
        self.assertEqual(p['case_id'],row['case_id'])
        self.assertIn('method_attempt_001',p['evidence_paths']['counterpart'])
        self.assertFalse(p['text_evidence_truncated'])
        self.assertEqual(set(p['checks']),set(M.Q.CHECKS))


if __name__=='__main__':unittest.main()
