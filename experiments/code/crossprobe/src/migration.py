"""Screen, generate once, and execute a CrossProbe target on its frozen input."""

from pathlib import Path
import shutil
import sys

from experiments.code.shared.execution import execute_target
from experiments.code.shared.intent import build_source_intent_contract
from experiments.code.shared.reverse.execution import diagnostic, execute

from .flash import FlashAdapter
from .forward import CrossProbeAdapter, normalize_api
from .io import read_json
from .model import ModelResponseError, python_response, translation_messages


def forward_adapter(variant, mapping, docs):
    rows = []
    proposals = {}
    for api, decision in mapping.items():
        target = decision["target_api"]
        if target is None:
            continue
        rows.append({"tf_api": api, "pytorch_api": target, "tf_doc": docs[api]["doc"],
                     "pytorch_doc": docs[target]["doc"], "method": decision.get("rule", variant),
                     "similarity": decision.get("score", 0)})
        if variant == "flash":
            proposals[normalize_api(api)] = decision["proposal"]
    if variant == "flash":
        return FlashAdapter(rows, docs, proposals)
    return CrossProbeAdapter(rows, docs)


def target_attempt(folder):
    for index in range(1, len(list(folder.glob("execution-*"))) + 2):
        output = folder / f"execution-{index}"
        if (output / "execution.json").is_file():
            execution = read_json(output / "execution.json")
            if execution.get("reason") not in {"runner_error", "not_started"}:
                return output, execution
        if not output.exists():
            return output, None
    raise RuntimeError("Could not allocate a target execution directory.")


def migrate_forward(case, fixture, adapter, client, settings, folder):
    api = case["tf_api"]
    source = (fixture / "source.py").read_text(encoding="utf-8")
    screening = adapter.screen(source, api)
    target = adapter.mapping.get(normalize_api(api), {}).get("pytorch_api")
    if not screening["eligible"]:
        return {"status": "screened_out", "executable": False, "screening": screening}
    messages = adapter.build_messages(source, build_source_intent_contract(case), api)
    messages[-1]["content"] += ("\n\nThe frozen archives source.npz and frozen_inputs.npz are beside the target script. "
                                "Use a path relative to __file__ to read them.")
    raw = client.ask(settings["migration_model"], messages, folder / "translation.json")
    try:
        code = python_response(raw)
    except ModelResponseError as exc:
        return {"status": "invalid_model_output", "executable": False, "screening": screening,
                "error": str(exc), "target_api": target}
    output, execution = target_attempt(folder)
    if execution is None:
        output.mkdir(parents=True)
        for name in ("source.npz", "frozen_inputs.npz"):
            shutil.copyfile(fixture / name, output / name)
        execution = execute_target(code, output, python_executable=sys.executable,
                                   timeout_seconds=settings["execution_timeout_seconds"],
                                   seed=case["seed"], expected_api=target)
    if execution.get("reason") in {"runner_error", "not_started"}:
        raise RuntimeError(f"PyTorch executor failed to start: {output}")
    return {"status": execution["reason"], "executable": execution["executable"],
            "target_api": target, "screening": screening, "execution": execution}


def migrate_reverse(case, fixture, decision, docs, client, settings, folder):
    api = decision["target_api"]
    if not api:
        return {"status": "screened_out", "executable": False, "matching": decision}
    source = (fixture / "source.py").read_text(encoding="utf-8")
    messages = translation_messages(case, source, api, docs,
                                    "CrossProbe: use the screened API and documentation for one translation.")
    raw = client.ask(settings["migration_model"], messages, folder / "translation.json")
    try:
        body = python_response(raw)
    except ModelResponseError as exc:
        return {"status": "invalid_model_output", "executable": False, "matching": decision,
                "error": str(exc), "target_api": api}
    output, execution = target_attempt(folder)
    if execution is None:
        execution = execute("tf", case, fixture, output, settings["execution_timeout_seconds"], body=body)
    execution.update(expected_api=api, target_code_path=execution.get("code_path"), output_dir=str(output))
    return {"status": execution["status"], "executable": execution["executable"], "target_api": api,
            "execution": execution, "matching": decision,
            "numeric_diagnostic": diagnostic(fixture, output, settings)}


def reverse_audit_case(case, fixture):
    return {**case, "tf_api": case["source_api"], "source_code_path": str(fixture / "source.py"),
            "inputs_path": str(fixture / "inputs.npz"), "frozen_case_path": str(fixture / "frozen_case.json"),
            "original_case": {"description": "FreeFuzz argVS case with frozen arguments",
                              "arguments": case["argument_values"]},
            "source_preflight": {"status": "eligible", "executable": True}}
