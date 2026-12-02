from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

FILE=Path(__file__).resolve().parents[1]/"code/run_full.py"
spec=importlib.util.spec_from_file_location("tested_run_full",FILE)
full=importlib.util.module_from_spec(spec);spec.loader.exec_module(full)


def generation():
    return {"model":"qwen-plus-fixture","temperature":0,"max_output_tokens":32,"enable_thinking":False,
        "base_url":"https://example.invalid/v1","request_timeout_seconds":3,"transport_retries":1,
        "key_environment":"FULL_EXPERIMENT_FIXTURE_KEY","repair_bound":3,"fuzzing_bound":3,
        "crossprobe_generations_per_case":1,"method_python":sys.executable,"execution_timeout_seconds":10}


def response(content="fixture"):
    raw={"id":"response-fixture","model":"qwen-plus-fixture","choices":[{"message":{"content":content}}],"usage":{"total_tokens":7}}
    return full.restored_response(raw)


def budget(run,http=100,tokens=1000000):
    full.atomic(run/"budget.json",{"http_limit":http,"token_limit":tokens,"http_reserved":0,"tokens_reserved":0,"reservations":{}})


class ReplayTests(unittest.TestCase):
    def test_auth_failure_opens_global_circuit_without_another_task_request(self):
        error=RuntimeError("private provider message");error.status_code=401
        with tempfile.TemporaryDirectory() as folder,mock.patch.dict(os.environ,{"FULL_EXPERIMENT_FIXTURE_KEY":"fixture-only"}),mock.patch("openai.OpenAI") as sdk:
            root=Path(folder);budget(root);sdk.return_value.chat.completions.create.side_effect=error
            first=root/"t/0000/cf";second=root/"t/0001/au"
            with self.assertRaises(full.ProviderPaused):full.ResumeClient(generation(),first/"a/001/requests",task=first,run=root).create(messages=[])
            self.assertEqual(full.read_json(root/"provider_pause.json")["http_status"],401)
            with self.assertRaises(full.ProviderPaused):full.ResumeClient(generation(),second/"a/001/requests",task=second,run=root).create(messages=[])
            self.assertEqual(sdk.return_value.chat.completions.create.call_count,1)

    def test_three_consecutive_429_opens_circuit_and_clear_is_logged(self):
        error=RuntimeError("429");error.status_code=429
        with tempfile.TemporaryDirectory() as folder,mock.patch.dict(os.environ,{"FULL_EXPERIMENT_FIXTURE_KEY":"fixture-only"}),mock.patch("openai.OpenAI") as sdk,mock.patch.object(full.time,"sleep"):
            root=Path(folder);budget(root);sdk.return_value.chat.completions.create.side_effect=error
            first=root/"t/0000/cf";second=root/"t/0001/au"
            with self.assertRaises(full.QwenRequestError):full.ResumeClient(generation(),first/"a/001/requests",task=first,run=root).create(messages=[])
            self.assertFalse((root/"provider_pause.json").exists())
            with self.assertRaises(full.ProviderPaused):full.ResumeClient(generation(),second/"a/001/requests",task=second,run=root).create(messages=[])
            self.assertEqual(sdk.return_value.chat.completions.create.call_count,3)
            self.assertEqual(full.read_json(root/"provider_pause.json")["consecutive_429"],3)
            full.clear_provider_pause(root)
            self.assertFalse((root/"provider_pause.json").exists())
            self.assertEqual(len(list((root/"provider_pauses").glob("*.json"))),1)
            self.assertIn("provider_circuit_explicitly_cleared",(root/"events.jsonl").read_text(encoding="utf8"))

    def test_durable_response_replayed_without_another_request_and_forced_model(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ,{"FULL_EXPERIMENT_FIXTURE_KEY":"fixture-only"}), mock.patch("openai.OpenAI") as sdk:
            root=Path(folder);task=root/"t/0000/cf";budget(root)
            sdk.return_value.chat.completions.create.return_value=response()
            first=full.ResumeClient(generation(),task/"a/001/requests",task=task,run=root,max_http_attempts=14,max_accounted_tokens=1000000)
            returned=first.create(model="untrusted",temperature=1,max_tokens=99,messages=[{"role":"user","content":"fixed"}])
            self.assertEqual(returned.choices[0].message.content,"fixture")
            kwargs=sdk.return_value.chat.completions.create.call_args.kwargs
            self.assertEqual(kwargs["model"],"qwen-plus-fixture");self.assertEqual(kwargs["temperature"],0)
            second=full.ResumeClient(generation(),task/"a/002/requests",task=task,run=root,max_http_attempts=14,max_accounted_tokens=1000000)
            restored=second.create(messages=[{"role":"user","content":"fixed"}])
            self.assertEqual(restored.choices[0].message.content,"fixture")
            self.assertEqual(sdk.return_value.chat.completions.create.call_count,1)
            self.assertEqual(second.replays,1)
            self.assertEqual(full.read_json(root/"budget.json")["http_reserved"],1)

    def test_dispatch_is_fsynced_before_sdk_and_unknown_is_never_retried(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ,{"FULL_EXPERIMENT_FIXTURE_KEY":"fixture-only"}), mock.patch("openai.OpenAI") as sdk:
            root=Path(folder);task=root/"t/0000/au";budget(root)
            def fail(**kwargs):
                records=full.request_rows(task)
                self.assertEqual(len(records),1)
                self.assertEqual(records[0][1]["status"],"dispatched_outcome_unknown")
                raise RuntimeError("SDK transport exception may contain sensitive headers")
            sdk.return_value.chat.completions.create.side_effect=fail
            client=full.ResumeClient(generation(),task/"a/001/requests",task=task,run=root)
            with self.assertRaises(full.PendingReconciliation):client.create(messages=[])
            self.assertEqual(sdk.return_value.chat.completions.create.call_count,1)
            self.assertEqual(full.request_rows(task)[0][1]["status"],"transport_outcome_unknown")
            second=full.ResumeClient(generation(),task/"a/002/requests",task=task,run=root)
            with self.assertRaises(full.PendingReconciliation):second.create(messages=[])
            self.assertEqual(sdk.return_value.chat.completions.create.call_count,1)
            self.assertNotIn("sensitive headers",full.request_rows(task)[0][0].read_text(encoding="utf8"))

    def test_known_rejected_429_can_retry_and_completed_reply_is_replayed(self):
        error=RuntimeError("429");error.status_code=429
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ,{"FULL_EXPERIMENT_FIXTURE_KEY":"fixture-only"}), mock.patch("openai.OpenAI") as sdk, mock.patch.object(full.time,"sleep"):
            root=Path(folder);task=root/"t/0000/au";budget(root)
            sdk.return_value.chat.completions.create.side_effect=[error,response("success")]
            client=full.ResumeClient(generation(),task/"a/001/requests",task=task,run=root)
            self.assertEqual(client.create(messages=[]).choices[0].message.content,"success")
            self.assertEqual({r["status"] for _,r in full.request_rows(task)},{"known_rejected","completed"})
            second=full.ResumeClient(generation(),task/"a/002/requests",task=task,run=root)
            self.assertEqual(second.create(messages=[]).choices[0].message.content,"success")
            self.assertEqual(sdk.return_value.chat.completions.create.call_count,2)

    def test_sequence_request_mismatch_never_sends_new_prompt(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ,{"FULL_EXPERIMENT_FIXTURE_KEY":"fixture-only"}), mock.patch("openai.OpenAI") as sdk:
            root=Path(folder);task=root/"t/0000/cf";budget(root)
            sdk.return_value.chat.completions.create.return_value=response()
            full.ResumeClient(generation(),task/"a/001/requests",task=task,run=root).create(messages=[{"role":"user","content":"before"}])
            next_client=full.ResumeClient(generation(),task/"a/002/requests",task=task,run=root)
            with self.assertRaises(full.PendingReconciliation):next_client.create(messages=[{"role":"user","content":"after"}])
            self.assertEqual(sdk.return_value.chat.completions.create.call_count,1)

    def test_reconciliation_requires_hash_bound_evidence_and_can_restore_paid_response(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);task=root/"t/0000/bt"
            full.atomic(task/"reconciliations.json",{"x":{"status":"confirmed_no_generation","reviewer":"human","evidence_path":"missing","evidence_sha256":"bad"}})
            with self.assertRaises(full.PendingReconciliation):full.resolutions(task)

    def test_recovered_response_is_replayed_with_no_sdk_call(self):
        with tempfile.TemporaryDirectory() as folder,mock.patch.dict(os.environ,{"FULL_EXPERIMENT_FIXTURE_KEY":"fixture-only"}),mock.patch("openai.OpenAI") as sdk:
            root=Path(folder);task=root/"t/0000/au";budget(root)
            req=full.request_spec({"messages":[]},generation())
            full.atomic(task/"a/001/requests/unknown.json",dict(call_id="lost",sequence=1,request_sha256=full.digest(req),status="dispatched_outcome_unknown",reserved_accounted_tokens=100))
            evidence=root/"provider_recovered.json";full.atomic(evidence,response("recovered").model_dump())
            full.atomic(task/"reconciliations.json",{"lost":{"status":"recovered_response","reviewer":"provider-audit","evidence_path":str(evidence),"evidence_sha256":full.sha256(evidence)}})
            result=full.ResumeClient(generation(),task/"a/002/requests",task=task,run=root).create(messages=[])
            self.assertEqual(result.choices[0].message.content,"recovered")
            sdk.return_value.chat.completions.create.assert_not_called()

    def test_conflicting_paid_replies_are_not_cherry_picked(self):
        with tempfile.TemporaryDirectory() as folder,mock.patch.dict(os.environ,{"FULL_EXPERIMENT_FIXTURE_KEY":"fixture-only"}),mock.patch("openai.OpenAI") as sdk:
            root=Path(folder);task=root/"t/0000/au";budget(root)
            req=full.request_spec({"messages":[]},generation())
            for index in range(2):full.atomic(task/f"a/00{index+1}/requests/completed.json",dict(call_id=str(index),sequence=1,request_sha256=full.digest(req),status="completed",response=response(str(index)).model_dump(),reserved_accounted_tokens=100))
            with self.assertRaises(full.PendingReconciliation):full.ResumeClient(generation(),task/"a/003/requests",task=task,run=root).create(messages=[])
            sdk.return_value.chat.completions.create.assert_not_called()


class PersistenceTests(unittest.TestCase):
    def test_campaign_only_crash_bootstrap_is_idempotently_rebuilt(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/"source.json";case={"case_id":"x"}
            full.atomic(source,[case,{"case_id":"excluded"}])
            campaign={"cases":[case]};full.atomic(root/"campaign.json",campaign)
            cfg={"source_cases":str(source),"campaign_max_http_attempts":20,"campaign_max_accounted_tokens":1000}
            with mock.patch.object(full,"fixture_ok",return_value=True),mock.patch.object(full,"build_source_intent_contract",side_effect=lambda c:dict(case_id=c["case_id"],frozen=True)),mock.patch.object(full,"prefill_pilot",return_value={"compatible_references":3}) as prefill:
                full.ensure_bootstrap(cfg,root,campaign)
                self.assertEqual(full.read_json(root/"budget.json")["http_reserved"],0)
                self.assertEqual(full.read_json(root/"source_intent_contracts.json"),{"x":{"case_id":"x","frozen":True}})
                self.assertEqual(full.read_json(root/"source_exclusions.json"),[{"case_id":"excluded"}])
                b=full.read_json(root/"budget.json");b.update(http_reserved=7,tokens_reserved=700);full.atomic(root/"budget.json",b)
                full.ensure_bootstrap(cfg,root,campaign)
                self.assertEqual(full.read_json(root/"budget.json")["http_reserved"],7)
                self.assertEqual(prefill.call_count,2)

    def test_missing_budget_after_durable_request_is_never_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);case={"case_id":"x"}
            full.atomic(root/"t/0000/cf/a/001/requests/unknown.json",{"reserved_accounted_tokens":100})
            with mock.patch.object(full,"fixture_ok",return_value=True),mock.patch.object(full,"build_source_intent_contract",return_value={"frozen":True}),mock.patch.object(full,"prefill_pilot") as prefill:
                with self.assertRaisesRegex(RuntimeError,"Budget state missing"):
                    full.ensure_bootstrap({"campaign_max_http_attempts":20,"campaign_max_accounted_tokens":1000},root,{"cases":[case]})
            self.assertFalse((root/"budget.json").exists());prefill.assert_not_called()

    def test_heartbeat_persists_pid_batch_and_active_task(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);h=full.Heartbeat(root,interval=.02)
            try:
                h.start();h.batch(2);h.task("x",full.GROUPS[0],True);h.write()
                value=full.read_json(root/"heartbeat.json")
                self.assertEqual(value["pid"],os.getpid());self.assertEqual(value["current_batch"],2)
                self.assertEqual(len(value["active_tasks"]),1)
            finally:h.finish()
            self.assertEqual(full.read_json(root/"heartbeat.json")["state"],"coordinator_stopped")

    def test_parallel_budget_reservations_do_not_overspend(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);budget(root,http=2,tokens=100)
            def reserve(i):
                try:full.reserve_budget(root,root/f"r{i}.json",50);return True
                except full.BudgetExceeded:return False
            with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(reserve,range(4)))
            self.assertEqual(sum(results),2)
            current=full.read_json(root/"budget.json")
            self.assertEqual(current["http_reserved"],2);self.assertEqual(current["tokens_reserved"],100)

    def test_events_are_complete_json_lines_and_redact_secrets(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with mock.patch.object(full.os,"fsync",wraps=os.fsync) as fsync:
                full.event(root,"one",api_key="sk-"+"x"*25)
                full.event(root,"two",value=2)
                self.assertGreaterEqual(fsync.call_count,2)
            lines=(root/"events.jsonl").read_text(encoding="utf8").splitlines()
            self.assertEqual([json.loads(s)["event"] for s in lines],["one","two"])
            self.assertNotIn("sk-",lines[0])

    def test_unknown_task_stays_pending_and_does_not_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);task=full.task_dir(root,0,full.GROUPS[0])
            full.atomic(task/"a/001/requests/s1.json",{"call_id":"unknown","sequence":1,"status":"dispatched_outcome_unknown"})
            with mock.patch.object(full,"launch_worker") as launch, mock.patch.object(full,"p1_reuse") as reuse:
                state=full.one_task({},root,0,{"case_id":"x"},full.GROUPS[0])
            self.assertEqual(state,"pending_reconciliation");launch.assert_not_called();reuse.assert_not_called()
            self.assertFalse((task/"terminal.json").exists())

    def test_durable_method_result_recovers_without_api_and_terminal_is_validated(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);group=full.GROUPS[2];task=full.task_dir(root,0,group)
            full.atomic(task/"reuse_checked.json",{"reused":False})
            out=task/"a/001"
            full.atomic(out/"method_result.json",{"status":"screened_out","target_code_path":None})
            full.atomic(out/"worker_state.json",{"returncode":0})
            cfg={"_generation":generation()};case={"case_id":"x","tf_api":"tf.abs","seed":17,"source_preflight":{"status":"eligible"}}
            with mock.patch.object(full,"launch_worker") as launch:
                self.assertEqual(full.one_task(cfg,root,0,case,group),"terminal")
                self.assertEqual(full.one_task(cfg,root,0,case,group),"skipped_terminal")
                launch.assert_not_called()
            self.assertTrue(full.terminal_valid(task))
            (out/"record.json").write_text("tamper",encoding="utf8")
            with self.assertRaises(RuntimeError):full.terminal_valid(task)

    def test_missing_export_stays_pending_not_s_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);group=full.GROUPS[0];task=full.task_dir(root,0,group)
            full.atomic(task/"reuse_checked.json",{"reused":False})
            full.atomic(task/"a/001/method_result.json",{"status":"completed","executable":True,"target_code_path":None})
            result=full.one_task({"_generation":generation()},root,0,{"case_id":"x","seed":17},group)
            self.assertEqual(result,"pending_export_failure");self.assertFalse((task/"terminal.json").exists())

    def test_worker_lease_prevents_an_orphan_from_being_dispatched_again(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);task=full.task_dir(root,0,full.GROUPS[1])
            with full.FileLock(task/".worker.lock"),mock.patch.object(full,"launch_worker") as launch:
                result=full.one_task({},root,0,{"case_id":"x"},full.GROUPS[1])
                self.assertEqual(result,"pending_live_worker");launch.assert_not_called()


class SummaryTests(unittest.TestCase):
    def test_provider_circuit_stops_later_groups_and_queued_cases(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);run=root/"results/f1";cases=[{"case_id":str(i),"seed":i} for i in range(3)]
            full.atomic(run/"campaign.json",{"cases":cases,"artifact_lock":{},"implementation_lock":{}})
            cfg={"_generation":generation(),"_file":str(root/"cfg.json")}
            def rejected(*args):full.provider_response(run,401);return "pending_provider_pause"
            summary={"complete_paired_N":0,"pending_case_N":3,"provider_paused":True}
            with mock.patch.object(full,"ROOT",root),mock.patch.object(full,"config",return_value=cfg),mock.patch.object(full,"assert_lock"),mock.patch.object(full,"ensure_bootstrap",return_value={"compatible_references":0,"expected_tasks":0}),mock.patch.object(full,"fixture_ok",return_value=True),mock.patch.object(full,"one_task",side_effect=rejected) as task,mock.patch.object(full,"summarize",return_value=summary),mock.patch.dict(os.environ,{"FULL_EXPERIMENT_FIXTURE_KEY":"fixture-only"}):
                result=full._execute_impl(resume=True)
            self.assertTrue(result["provider_paused"])
            self.assertLessEqual(task.call_count,2)

    def test_only_complete_three_group_cases_enter_interim_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);cases=[{"case_id":"x"},{"case_id":"y"}]
            full.atomic(root/"campaign.json",{"cases":cases})
            for index,case in enumerate(cases):
                for group in full.GROUPS[:3 if index==0 else 1]:
                    task=full.task_dir(root,index,group);out=task/"a/001"
                    record={"case_id":case["case_id"],"group":group,"method":group,"status":"screened_out","executable":False}
                    audit=full.build_audit_record(case,group,{"executable":False})
                    full.atomic(out/"record.json",record);full.atomic(out/"audit.json",audit)
                    full.finish_task(task,out/"record.json",out/"audit.json")
            result=full.summarize(root,batch=0)
            self.assertEqual(result["eligible_source_N"],2);self.assertEqual(result["complete_paired_N"],1)
            self.assertEqual(result["pending_case_N"],1)
            self.assertEqual(set(result["metrics_on_complete_paired_cases_only"]),set(full.GROUPS))
            self.assertTrue(all(v["N"]==1 for v in result["metrics_on_complete_paired_cases_only"].values()))
            self.assertFalse(result["campaign_complete"])

    def test_exact_group_config_rejects_v4(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"config.json"
            full.atomic(p,{"groups":[*full.GROUPS,"crossprobe_qwen_plus_v4"],"group_configs":{}})
            with self.assertRaises(ValueError):full.config(p)


if __name__=="__main__":unittest.main()
