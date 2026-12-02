"""Send the online model requests for a single PT→TF campaign."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import worker_lock

from ..code.common import METHOD_ROOT, ROOT, digest, read, run_name, sha, write
from ..code.llm import Qwen


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def campaign_root(name):
    return ROOT / 'results' / run_name(name)


def ledger_root(name):
    return (METHOD_ROOT['craft'] / 'results' / run_name(name)).resolve()


class ModelRequestError(RuntimeError):
    def __init__(self, message, http_status=None, retryable=False):
        super().__init__(message)
        self.http_status = http_status
        self.retryable = retryable


class RelayClient:
    """Leave network access with the relay and execution with the local worker."""

    def __init__(self, name, protocol, batch, *, root=None, ledgers=None):
        self.relay = (root or campaign_root(name)) / 'model_relay' / f'batch_{batch:04d}'
        self.ledgers = ledgers or ledger_root(name)
        self.timeout = 2 * protocol['request_timeout_seconds'] * (protocol['transport_retries'] + 1) + 60

    def ask(self, model, messages, path):
        path = Path(path).resolve()
        request_id = uuid4().hex
        request_path = self.relay / 'requests' / f'{request_id}.json'
        reply_path = self.relay / 'replies' / f'{request_id}.json'
        write(request_path, {'model': model, 'messages': messages,
                             'ledger': path.relative_to(self.ledgers).as_posix(), 'queued_utc': utc_now()})
        deadline = time.monotonic() + self.timeout
        while not reply_path.is_file():
            if time.monotonic() >= deadline:
                raise ModelRequestError(f'Timed out waiting for the relay receipt {request_id}.')
            time.sleep(0.35)
        reply = read(reply_path)
        if not reply['ok']:
            raise ModelRequestError(reply['error'], reply.get('http_status'), reply.get('retryable', False))
        response = read(path)
        if response['status'] != 'completed':
            raise RuntimeError(f'Incomplete saved response for relay request {request_id}.')
        return response['content']


LOCAL_PATH = re.compile(r"(?i)(?:\b[A-Z]:[\\/]|/(?:Users|home)/)[^\n\r\t'\"<>|]*")
KEY_TEXT = re.compile(r'\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b')


def redact_feedback(messages):
    marker = '\nPrevious attempt evidence:\n'
    sanitized = []
    for message in messages:
        text, separator, raw = message['content'].partition(marker)
        if separator:
            details = json.loads(raw)
            for key in ('target_error', 'target_code', 'reason'):
                if isinstance(details.get(key), str):
                    details[key] = LOCAL_PATH.sub('[local path]', details[key])
            text += separator + json.dumps(details, ensure_ascii=False)
        if KEY_TEXT.search(text):
            raise ValueError('Request contains an unexpected credential-like string.')
        sanitized.append({**message, 'content': text})
    return sanitized


def receive(client, protocol, ledgers, paths, request_path, reply_path):
    ledger = None
    try:
        request = read(request_path)
        relative = request['ledger']
        model = request['model']
        if model == protocol['flash_matching_model']:
            permitted = r'crossprobe_flash/matching/requests/[a-f0-9]{16}\.json'
        elif model == protocol['migration_model']:
            permitted = (r'(?:craft/tasks/pttf-[a-f0-9]{16}/requests/(?:repair|fuzz)_0[1-3]'
                         r'|crossprobe_(?:flash|bert)/tasks/pttf-[a-f0-9]{16}/requests/translation)\.json')
        else:
            raise ValueError('Model is outside this campaign protocol.')
        if relative not in paths or not re.fullmatch(permitted, relative):
            raise ValueError('Unexpected request ledger path for this model.')
        ledger = (ledgers / relative).resolve()
        if ledger.relative_to(ledgers).as_posix() != relative:
            raise ValueError('Request ledger resolves outside its expected location.')
        messages = request['messages']
        if not isinstance(messages, list) or not messages or any(
                set(message) != {'role', 'content'} or message['role'] not in ('user', 'system')
                or not isinstance(message['content'], str) for message in messages):
            raise ValueError('Unexpected model message schema.')
        messages = redact_feedback(messages)
        transport_timeout = protocol['request_timeout_seconds']
        if ledger.is_file():
            previous = read(ledger)
            if previous.get('status') == 'request_error':
                write(reply_path.parent.parent / 'request_errors' / request_path.name, previous)
                if previous.get('error_type') == 'APITimeoutError':
                    transport_timeout *= 2
                    client = Qwen({**protocol, 'request_timeout_seconds': transport_timeout})
        client.ask(model, messages, ledger)
        reply = {'ok': True, 'transport_timeout_seconds': transport_timeout}
    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
        saved = read(ledger) if ledger is not None and ledger.is_file() else {}
        status = saved.get('http_status')
        transient = status in (408, 429, 500, 502, 503, 504) or saved.get('error_type') in (
            'APITimeoutError', 'APIConnectionError',
        )
        reply = {'ok': False, 'error': str(exc), 'http_status': status,
                 'retryable': saved.get('status') == 'request_error' and transient}
    write(reply_path, {**reply, 'received_utc': utc_now()})


def serve(name, batch, *, root=None, ledgers=None):
    root = root or campaign_root(name)
    ledgers = ledgers or ledger_root(name)
    relay = root / 'model_relay' / f'batch_{batch:04d}'
    batch_path = root / 'batches' / f'batch_{batch:04d}.json'
    protocol = read(root / 'campaign.json')['protocol']
    if (protocol['base_url'] != 'https://dashscope.aliyuncs.com/compatible-mode/v1'
            or protocol['key_environment'] != 'CRAFT_PT2TF_API_KEY'
            or protocol['flash_matching_model'] != 'qwen-flash'
            or protocol['migration_model'] != 'qwen-plus-2025-12-01'):
        raise ValueError('The run does not use the configured CRAFT/Flash DashScope protocol.')
    key_name = protocol['key_environment']
    if not os.environ.get(key_name) and os.environ.get('DASHSCOPE_API_KEY'):
        os.environ[key_name] = os.environ['DASHSCOPE_API_KEY']
    client = Qwen(protocol)
    pending = read(batch_path)
    if (pending['batch'] != batch or not 0 < pending['N'] <= protocol['batch_size']
            or len(set(pending['source_case_ids'])) != pending['N']):
        raise ValueError('Invalid recorded batch scope.')
    methods = set(pending['methods'])
    bert_only = methods == {'crossprobe_bert'}
    craft_only = methods == {'craft'}
    if not bert_only and not craft_only and methods != {'craft', 'crossprobe_flash'}:
        raise ValueError('Invalid recorded model relay methods.')
    if bert_only or craft_only:
        source_index = root / 'data' / 'source_cases.json'
        if sha(source_index) != read(root / 'data' / 'prepared.json')['source_cases_sha256']:
            raise ValueError('The source manifest does not match the frozen evidence.')
        sources = {record['case_id']: record for record in read(source_index)}
    if craft_only:
        plan = read(root / 'batch_plan.json')
        size = protocol['batch_size']
        start = size * (batch - 1)
        if plan['methods'] != ['craft'] or pending['source_case_ids'] != plan['source_order'][start:start + size]:
            raise ValueError('The CRAFT batch differs from its authorized frozen scope.')
    paths = set()
    for case_id in pending['source_case_ids']:
        source = sources[case_id] if bert_only or craft_only else read(root / 'sources' / case_id / 'terminal.json')
        if source['source_status'] != 'eligible' or source['case_id'] != case_id:
            raise ValueError('Unexpected source terminal in the batch.')
        if bert_only:
            paths.add(f'crossprobe_bert/tasks/{case_id}/requests/translation.json')
            continue
        if 'crossprobe_flash' in methods:
            paths.add(f'crossprobe_flash/matching/requests/{digest(source["source_api"])[:16]}.json')
            paths.add(f'crossprobe_flash/tasks/{case_id}/requests/translation.json')
        for i in range(1, protocol['craft_repair_bound'] + 1):
            paths.add(f'craft/tasks/{case_id}/requests/repair_{i:02d}.json')
        for i in range(1, protocol['craft_fuzz_bound'] + 1):
            paths.add(f'craft/tasks/{case_id}/requests/fuzz_{i:02d}.json')
    inbox, outbox = relay / 'requests', relay / 'replies'
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)
    with worker_lock(relay), ThreadPoolExecutor(max_workers=4) as pool:
        print(f'DashScope relay ready (PID {os.getpid()})', flush=True)
        seen = {path.stem for path in outbox.glob('*.json')}
        active = {}
        ledgers_active = set()
        idle_since = time.monotonic()
        while True:
            for request_id, (relative, future) in list(active.items()):
                if future.done():
                    future.result()
                    ledgers_active.remove(relative)
                    seen.add(request_id)
                    del active[request_id]
            if len(active) < 4:
                for path in inbox.glob('*.json'):
                    if path.stem in seen or path.stem in active:
                        continue
                    relative = read(path).get('ledger')
                    if relative in ledgers_active:
                        continue
                    future = pool.submit(receive, client, protocol, ledgers, paths, path, outbox / path.name)
                    active[path.stem] = (relative, future)
                    ledgers_active.add(relative)
                    if len(active) == 4:
                        break
            if active:
                idle_since = time.monotonic()
            else:
                if read(batch_path)['complete']:
                    print(f'Batch {batch} completed.', flush=True)
                    return
                progress_path = root / 'progress.json'
                progress = read(progress_path) if progress_path.is_file() else {}
                if progress.get('phase') == 'batch_incomplete' and progress.get('batch') == batch:
                    return
                if time.monotonic() - idle_since > 300:
                    print(f'Batch {batch} has had five minutes without queued requests.', flush=True)
                    return
            time.sleep(0.35)


def serve_remaining(name, start_batch, *, root=None, ledgers=None):
    root = root or campaign_root(name)
    plan = read(root / 'batch_plan.json')
    authorized = read(root / 'dashscope_authorization.json')
    if (authorized['methods'] != plan['methods'] or authorized['batch_size'] != plan['batch_size']
            or authorized['endpoint'] != 'https://dashscope.aliyuncs.com/compatible-mode/v1'):
        raise ValueError('Authorization receipt differs from the recorded campaign scope.')
    limit = math.ceil(plan.get('source_N', plan['source_candidates']) / plan['batch_size'])
    for batch in range(start_batch, limit + 1):
        path = root / 'batches' / f'batch_{batch:04d}.json'
        while not path.is_file():
            progress = read(root / 'progress.json')
            if progress['phase'] == 'execution_complete':
                return
            if progress['phase'] == 'batch_incomplete':
                raise RuntimeError(f"Batch {progress['batch']} stopped with pending attempts.")
            time.sleep(1)
        if not read(path)['complete']:
            serve(name, batch, root=root, ledgers=ledgers)
        if not read(path)['complete']:
            raise RuntimeError(f'Batch {batch} still has pending attempts.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--batch', required=True, type=int)
    parser.add_argument('--remaining', action='store_true')
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive.')
    if args.remaining:
        serve_remaining(args.run_name, args.batch)
    else:
        serve(args.run_name, args.batch)
