"""Qwen-only OpenAI-compatible client; requests and outcomes recorded without keys."""
from __future__ import annotations
import json
import os
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from common import sanitized, utc_now, write_json

class QwenRequestError(RuntimeError):
    """Sanitized, known request infrastructure failure understood by both adapters."""
    pass

class BudgetExceeded(QwenRequestError):
    pass

class QwenClient:
    def __init__(self, config, output_dir, *, max_http_attempts=None, max_accounted_tokens=None):
        from openai import OpenAI
        self.config = dict(config)
        if not self.config['model'].startswith('qwen-plus'):
            raise ValueError('Only qwen-plus family is allowed by this experiment')
        key = os.environ.get(config['key_environment'])
        if not key:
            raise RuntimeError('Missing experiment-specific API key environment variable; no fallback key is used')
        self._sdk = OpenAI(api_key=key, base_url=config['base_url'],
                           timeout=config['request_timeout_seconds'], max_retries=0)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_http_attempts = max_http_attempts
        self.max_accounted_tokens = max_accounted_tokens
        self.attempt_count = 0
        self.accounted_tokens = 0
        self._lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        # Force the same model and sampling configuration even for native CRAFT calls.
        kwargs.update(model=self.config['model'], temperature=self.config['temperature'],
                      max_tokens=self.config['max_output_tokens'])
        extra = dict(kwargs.get('extra_body') or {})
        extra['enable_thinking'] = False
        kwargs['extra_body'] = extra
        reserve = (len(json.dumps(kwargs.get('messages', []), ensure_ascii=False).encode('utf-8'))
                   + 1024 + self.config['max_output_tokens'])
        for retry in range(self.config['transport_retries'] + 1):
            with self._lock:
                if self.max_http_attempts is not None and self.attempt_count >= self.max_http_attempts:
                    raise BudgetExceeded('HTTP attempt bound reached; campaign is incomplete')
                if self.max_accounted_tokens is not None and self.accounted_tokens + reserve > self.max_accounted_tokens:
                    raise BudgetExceeded('Conservative token protection reached; campaign is incomplete')
                self.attempt_count += 1
                self.accounted_tokens += reserve
                call_id = f'{self.attempt_count:05d}_{uuid.uuid4().hex[:8]}'
            record = {'call_id': call_id, 'started_utc': utc_now(), 'retry': retry,
                      'status': 'dispatched_outcome_unknown', 'request': sanitized(kwargs),
                      'reserved_accounted_tokens': reserve}
            path = self.output_dir / f'{call_id}.json'
            write_json(path, record)  # Durable before network I/O.
            started = time.monotonic()
            try:
                response = self._sdk.chat.completions.create(**kwargs)
                usage = response.usage.model_dump() if response.usage else None
                record.update(status='completed', finished_utc=utc_now(),
                              elapsed_seconds=time.monotonic()-started, usage=usage,
                              response_model=response.model, response_id=response.id,
                              response=sanitized(response.model_dump()))
                write_json(path, record)
                return response
            except Exception as exc:
                status_code = getattr(exc, 'status_code', None)
                # Do not serialize SDK repr/request headers or exception messages.
                record.update(status='request_error', finished_utc=utc_now(),
                              elapsed_seconds=time.monotonic()-started,
                              error_type=type(exc).__name__, status_code=status_code)
                write_json(path, record)
                transient = status_code in (408, 429, 500, 502, 503, 504) or type(exc).__name__ in ('APITimeoutError','APIConnectionError')
                if not transient or retry >= self.config['transport_retries']:
                    raise QwenRequestError(f'Qwen request failed: {type(exc).__name__}, HTTP {status_code}') from None
                time.sleep(min(2 ** retry, 4))

    def accounting(self):
        rows = [json.loads(p.read_text(encoding='utf-8')) for p in self.output_dir.glob('*.json')]
        usages = [r['usage'] for r in rows if r.get('usage') is not None]
        return {'http_attempts': len(rows), 'known_total_tokens': sum(u.get('total_tokens',0) for u in usages),
                'usage_missing_attempts': len(rows)-len(usages),
                'conservative_accounted_tokens': sum(r['reserved_accounted_tokens'] for r in rows)}
