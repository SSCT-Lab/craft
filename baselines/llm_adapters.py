"""Reviewable transport-only patches applied to per-run upstream copies."""
from __future__ import annotations

import ast
import difflib
import shutil
import textwrap
from pathlib import Path


def replace_function(source: str, name: str, replacement: str, owner: str | None = None) -> str:
    tree = ast.parse(source)
    scope = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner).body if owner else tree.body
    node = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines(keepends=True)
    new = textwrap.dedent(replacement).strip() + "\n"
    if owner:
        new = textwrap.indent(new, " " * node.col_offset)
    return "".join(lines[:node.lineno - 1]) + new + "".join(lines[node.end_lineno:])


def patch_llm(name: str, work: Path) -> str:
    if name not in ("dllens", "mirrorfuzz"):
        return ""
    cwd = work if name == "dllens" else work / "MirrorFuzz/src"
    shutil.copy2(Path(__file__).with_name("llm.py"), cwd / "_craft_llm.py")
    relative = "codes/chatgpt.py" if name == "dllens" else "utils/utils.py"
    path = cwd / relative
    original = path.read_text(encoding="utf-8")
    updated = original
    if name == "dllens":
        updated = updated.replace("import openai\n", "").replace("from utils.utils import count_tokens\n", "")
        updated = replace_function(updated, "load_api", '''
            def load_api(api_key_file):
                # Authentication is resolved by the shared client at request time.
                return ""
        ''', "ChatGPTCall")
        updated = replace_function(updated, "ask_gpt_openai", '''
            def ask_gpt_openai(self, messages, timeout=300, temperature=0.8, num_choices=1, max_token=256):
                from _craft_llm import from_environment
                # Preserve upstream's len(text)/4 prompt-length rejection rule.
                # This heuristic is not used for billed-token accounting.
                estimated = sum((len(key) + len(value)) / 4 for message in messages for key, value in message.items())
                if estimated > 2500:
                    return ["" for _ in range(num_choices)]
                result = from_environment("dllens").complete(messages, n=num_choices)
                usage = result.get("usage") or {}
                self.prompt_tokens += usage.get("prompt_tokens", 0)
                self.completion_tokens += usage.get("completion_tokens", 0)
                return [choice["message"]["content"] for choice in result["choices"]]
        ''', "ChatGPTCall")
        updated = replace_function(updated, "current_cost", '''
            def current_cost(self):
                from _craft_llm import from_environment, summary
                return summary(from_environment("dllens").log)["cost_usd_estimated"]
        ''', "ChatGPTCall")
    else:
        updated = replace_function(updated, "query_llm", '''
            def query_llm(messages, model="CodeLlama-7B-Instruct-AWQ", api="openai", ip="192.168.1.1", port="8000"):
                from _craft_llm import from_environment
                start = time.monotonic()
                result = from_environment("mirrorfuzz").complete(messages)
                return result, time.monotonic() - start, "SUCCESS"
        ''')
    ast.parse(updated)
    path.write_text(updated, encoding="utf-8")
    return "".join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True), fromfile=relative, tofile=relative))
