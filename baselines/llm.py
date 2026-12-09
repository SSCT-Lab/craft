"""Shared OpenAI-compatible transport for controlled-backbone experiments.

No prompts or algorithms are changed here. Budgets use returned usage; an in-flight
request may cross a token/cost threshold. Request counts are bounded before send.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import ssl
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

_LOCK = threading.RLock()
_CLIENTS: dict[tuple[str, str, str], "Client"] = {}


class LLMStop(SystemExit):
    """Do not let upstream catch-all Exception handlers hide exhausted budgets."""


class LLMError(RuntimeError):
    pass


def validate(config: dict[str, Any], check_auth: bool = True) -> list[str]:
    llm, budget = config["llm"], config["budget"]
    issues = []
    if not isinstance(llm.get("model"), str) or not llm["model"].strip():
        issues.append("llm.model is unset")
    url = urlsplit(llm.get("base_url") or "")
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        issues.append("llm.base_url must be an http(s) API base URL without credentials/query/fragment")
    for key, low, high in (("temperature", 0, 2), ("top_p", 0, 1)):
        val = llm.get(key)
        if type(val) not in (int, float) or not math.isfinite(val) or not low <= val <= high:
            issues.append(f"llm.{key} must be in [{low}, {high}]")
    for key in ("max_output_tokens", "request_timeout_seconds"):
        if type(llm.get(key)) is not int or llm[key] <= 0:
            issues.append(f"llm.{key} must be a positive integer")
    if type(llm.get("max_retries")) is not int or not 0 <= llm["max_retries"] <= 5:
        issues.append("llm.max_retries must be an integer in [0, 5]")
    if llm.get("output_token_parameter") not in ("max_tokens", "max_completion_tokens"):
        issues.append("llm.output_token_parameter must be max_tokens or max_completion_tokens")
    if llm.get("mode") != "controlled":
        issues.append("shared transport supports llm.mode=controlled; omit the opt-in environment for native calls")
    if check_auth and llm.get("auth_required", True) and not os.getenv(llm.get("api_key_env", "CRAFT_BASELINE_API_KEY")):
        issues.append("configured API key environment variable is unset")
    for key in ("llm_token_limit", "llm_request_limit"):
        val = budget.get(key)
        if val is not None and (type(val) is not int or val <= 0):
            issues.append(f"budget.{key} must be null or a positive integer")
    for val, key in [(budget.get("llm_cost_limit_usd"), "budget.llm_cost_limit_usd"),
                     (llm.get("input_usd_per_million_tokens"), "llm.input_usd_per_million_tokens"),
                     (llm.get("output_usd_per_million_tokens"), "llm.output_usd_per_million_tokens")]:
        if val is not None and (type(val) not in (int, float) or not math.isfinite(val) or val < 0):
            issues.append(f"{key} must be null or a nonnegative finite number")
    if budget.get("llm_cost_limit_usd") is not None and any(llm.get(k) is None for k in ("input_usd_per_million_tokens", "output_usd_per_million_tokens")):
        issues.append("a cost limit requires both explicit model prices")
    return issues


def summary(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    sent = {r["request_id"] for r in rows if r["event"] == "request"}
    finished = {r["request_id"] for r in rows if r["event"] == "response"}
    responses = [r for r in rows if r["event"] == "response"]
    successful = [r for r in responses if r["status"] == "ok"]
    unknown = bool(sent - finished) or any(r.get("accounting_unknown", False) for r in responses)
    costs = [r.get("cost_usd_estimated") for r in successful]
    return {"requests": len(sent), "successful_requests": len(successful),
            "known_prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in responses),
            "known_completion_tokens": sum(r.get("completion_tokens") or 0 for r in responses),
            "accounting_unknown": unknown,
            "cost_usd_estimated": None if unknown or any(c is None for c in costs) else sum(costs),
            "stop_reason": next((r["reason"] for r in reversed(rows) if r["event"] == "stop"), None)}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


class Client:
    def __init__(self, config: dict[str, Any], log: Path, tool: str):
        errors = validate(config)
        if errors:
            raise ValueError("; ".join(errors))
        self.config, self.llm, self.budget = config, config["llm"], config["budget"]
        self.log, self.tool, self.model = log.resolve(), tool, config["llm"]["model"]
        self.log.parent.mkdir(parents=True, exist_ok=True)
        # Bind a ledger to one tool/model/protocol, including on process restart.
        self.fingerprint = hashlib.sha256(json.dumps({"tool": tool, "llm": self.llm, "budget": self.budget}, sort_keys=True).encode()).hexdigest()

    def _append(self, event: dict[str, Any]) -> None:
        event.update(tool=self.tool, time_unix=time.time(), protocol_sha256=self.fingerprint)
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _stop(self, reason: str) -> None:
        self._append({"event": "stop", "reason": reason})
        raise LLMStop(reason)

    def _guard(self) -> None:
        if self.log.exists() and self.log.stat().st_size:
            with self.log.open() as f:
                first = json.loads(next(f))
            if first.get("protocol_sha256") != self.fingerprint:
                raise ValueError("Cannot reuse an LLM ledger for a different tool/model/protocol")
        totals = summary(self.log)
        limits = self.budget
        if totals["stop_reason"]:
            raise LLMStop(totals["stop_reason"])
        if totals["accounting_unknown"] and (limits.get("llm_token_limit") is not None or limits.get("llm_cost_limit_usd") is not None):
            self._stop("llm_usage_unknown")
        checks = [("llm_request_limit", totals["requests"]),
                  ("llm_token_limit", totals["known_prompt_tokens"] + totals["known_completion_tokens"]),
                  ("llm_cost_limit_usd", totals["cost_usd_estimated"])]
        for key, actual in checks:
            if limits.get(key) is not None and actual is not None and actual >= limits[key]:
                self._stop(key + "_reached")

    def complete(self, messages: list[dict[str, Any]], n: int = 1) -> dict[str, Any]:
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        payload = {"model": self.model, "messages": messages, "n": n,
                   "temperature": self.llm["temperature"], "top_p": self.llm["top_p"],
                   self.llm["output_token_parameter"]: self.llm["max_output_tokens"], "stream": False}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        headers = {"Content-Type": "application/json"}
        key = os.getenv(self.llm.get("api_key_env", "CRAFT_BASELINE_API_KEY"))
        if key:
            headers["Authorization"] = f"Bearer {key}"
        endpoint = self.llm["base_url"].rstrip("/") + "/chat/completions"
        context = ssl.create_default_context()
        try:
            import certifi
            context.load_verify_locations(certifi.where())
        except ImportError:
            pass
        opener = build_opener(_NoRedirect(), HTTPSHandler(context=context))
        # A single ledger serializes even different processes; native worker count is recorded.
        with _LOCK, self.log.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                for attempt in range(self.llm["max_retries"] + 1):
                    self._guard()
                    request_id = uuid.uuid4().hex
                    self._append({"event": "request", "request_id": request_id, "attempt": attempt,
                        "requested_model": self.model, "request_sha256": hashlib.sha256(body).hexdigest(),
                        "temperature": payload["temperature"], "top_p": payload["top_p"], "n": n,
                        "max_output_tokens": self.llm["max_output_tokens"]})
                    start = time.monotonic()
                    try:
                        with opener.open(Request(endpoint, data=body, headers=headers), timeout=self.llm["request_timeout_seconds"]) as response:
                            raw = response.read()
                        result = json.loads(raw)
                        if not isinstance(result, dict):
                            self._append({"event": "response", "request_id": request_id,
                                "status": "invalid_response", "accounting_unknown": True,
                                "elapsed_seconds": time.monotonic() - start})
                            raise LLMError("Chat response must be an object; usage is unknown")
                        usage = result.get("usage") or {}
                        if not isinstance(usage, dict):
                            usage = {}
                        known = all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("prompt_tokens", "completion_tokens"))
                        event = {"event": "response", "request_id": request_id, "status": "ok",
                            "elapsed_seconds": time.monotonic() - start, "accounting_unknown": not known,
                            "served_model": result.get("model"), "response_sha256": hashlib.sha256(raw).hexdigest(),
                            "prompt_tokens": usage.get("prompt_tokens") if known else None,
                            "completion_tokens": usage.get("completion_tokens") if known else None,
                            "cost_usd_estimated": None}
                        if known and all(self.llm.get(k) is not None for k in ("input_usd_per_million_tokens", "output_usd_per_million_tokens")):
                            event["cost_usd_estimated"] = (usage["prompt_tokens"] * self.llm["input_usd_per_million_tokens"] + usage["completion_tokens"] * self.llm["output_usd_per_million_tokens"]) / 1e6
                        self._append(event)
                        if not known and (self.budget.get("llm_token_limit") is not None or self.budget.get("llm_cost_limit_usd") is not None):
                            self._stop("llm_usage_missing_in_response")
                        choices = result.get("choices")
                        if not isinstance(choices, list) or len(choices) != n or any(
                            not isinstance(c, dict) or not isinstance(c.get("message"), dict)
                            or not isinstance(c["message"].get("content"), str) for c in choices
                        ):
                            raise LLMError("Chat response must contain n textual choices; usage was recorded")
                        return result
                    except HTTPError as exc:
                        self._append({"event": "response", "request_id": request_id, "status": "http_error",
                            "http_status": exc.code, "elapsed_seconds": time.monotonic() - start,
                            "accounting_unknown": exc.code != 429})
                        # Only explicit rate limits are retried. Ambiguous network/5xx failures may have incurred cost.
                        if exc.code == 429 and attempt < self.llm["max_retries"]:
                            time.sleep(min(2**attempt, 4))
                            continue
                        raise LLMError(f"LLM endpoint returned HTTP {exc.code}; see usage ledger") from None
                    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                        self._append({"event": "response", "request_id": request_id, "status": "transport_or_json_error",
                                      "error_type": type(exc).__name__, "accounting_unknown": True,
                                      "elapsed_seconds": time.monotonic() - start})
                        raise LLMError("LLM transport/JSON failure; usage is unknown; no automatic replay") from None
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        raise LLMError("No LLM response")


def from_environment(tool: str) -> Client:
    path, log = os.environ.get("CRAFT_BASELINE_CONFIG"), os.environ.get("CRAFT_BASELINE_LLM_LOG")
    if not path or not log:
        raise ValueError("Set CRAFT_BASELINE_CONFIG and CRAFT_BASELINE_LLM_LOG for controlled LLM use")
    key = (str(Path(path).resolve()), str(Path(log).resolve()), tool)
    if key not in _CLIENTS:
        _CLIENTS[key] = Client(json.loads(Path(path).read_text()), Path(log), tool)
    return _CLIENTS[key]


class SDKClient:
    """Small adapter for the ChatCompletion fields actually used by CRAFT."""
    def __init__(self, tool: str = "craft"):
        self.backend = from_environment(tool)
        self.model = self.backend.model
        self.chat = SimpleNamespace(completions=self)

    def create(self, *, messages: list[dict[str, Any]], model: str, temperature: float = 0.1, max_tokens: int | None = None) -> SimpleNamespace:
        result = self.backend.complete(messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=c["message"]["content"])) for c in result["choices"]],
                               usage=SimpleNamespace(**(result.get("usage") or {})))


def craft_fuzz_client(key_path: str) -> Any:
    if os.getenv("CRAFT_BASELINE_CONFIG"):
        return SDKClient("craft")
    # Keep the legacy path when controlled comparison is not enabled.
    from component.migration.migrate_generate_tests import get_qwen_client
    return get_qwen_client(key_path)
