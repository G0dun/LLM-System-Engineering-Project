from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import (
    combined_dataset_hash,
    function_name_from_signature,
    load_jsonl,
    load_split_dataset,
)
from .ollama_client import OllamaClient, OllamaError
from .prompts import extract_code, initial_messages, public_feedback, validate_candidate
from .sandbox import DockerSandbox, SandboxError
from .telemetry import Telemetry, set_attributes, span_ids


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def append_attempt_once(path: Path, value: dict[str, Any]) -> None:
    """Avoid duplicate attempt rows if a process stops between log/state writes."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                existing = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                existing.get("event") != "model_error"
                and existing.get("run_id") == value.get("run_id")
                and existing.get("task_id") == value.get("task_id")
                and existing.get("split") == value.get("split")
                and existing.get("mode") == value.get("mode")
                and int(existing.get("repeat_no", 1)) == int(value.get("repeat_no", 1))
                and int(existing.get("attempt_no", -1)) == int(value.get("attempt_no", -2))
            ):
                return
    append_jsonl(path, value)


def attempt_seed(base_seed: int, task_index: int, attempt_no: int, repeat_no: int = 1) -> int:
    # The same task/repeat/attempt gets the same seed in Independent and Feedback.
    return base_seed + task_index * 1000 + (repeat_no - 1) * 1_000_000 + attempt_no


def evaluate_summary(attempts: list[dict[str, Any]], checkpoints: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {"attempts_completed": len(attempts)}
    for k in checkpoints:
        prefix = attempts[:k]
        out[f"solve@{k}"] = any(bool(a.get("hidden_pass")) for a in prefix)
        out[f"public_solve@{k}"] = any(bool(a.get("public_pass")) for a in prefix)
        out[f"hidden_pass_count@{k}"] = sum(bool(a.get("hidden_pass")) for a in prefix)
    successful = [a["attempt_no"] for a in attempts if a.get("hidden_pass")]
    out["first_hidden_pass_attempt"] = min(successful) if successful else None
    public_successful = [a["attempt_no"] for a in attempts if a.get("public_pass")]
    out["first_public_pass_attempt"] = min(public_successful) if public_successful else None
    out["provider_latency_ms_total"] = round(sum(a.get("provider_latency_ms", 0) for a in attempts), 2)
    out["execution_latency_ms_total"] = round(sum(a.get("execution_latency_ms", 0) for a in attempts), 2)
    out["prompt_tokens_total"] = sum(a.get("prompt_tokens") or 0 for a in attempts)
    out["completion_tokens_total"] = sum(a.get("completion_tokens") or 0 for a in attempts)
    out["tool_errors"] = sum(bool(a.get("tool_error")) for a in attempts)
    return out


def _retry_model_call(
    client: OllamaClient,
    model: str,
    messages: list[dict[str, str]],
    options: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    last_error: Exception | None = None
    for retry_no in range(int(config["model_retries"])):
        try:
            return client.chat(model, messages, options, bool(config.get("think", False)), str(config["keep_alive"]))
        except OllamaError as exc:
            last_error = exc
            if "HTTP 4" in str(exc) and "HTTP 429" not in str(exc):
                break
            if retry_no + 1 < int(config["model_retries"]):
                time.sleep(min(2 ** retry_no, 8))
    raise OllamaError(str(last_error or "Ollama request failed"))


def _new_state(task: dict[str, Any], mode: str, config_hash: str, dataset_hash: str, repeat_no: int) -> dict[str, Any]:
    return {
        "task_id": task["id"],
        "split": task.get("split"),
        "mode": mode,
        "repeat_no": repeat_no,
        "config_hash": config_hash,
        "dataset_hash": dataset_hash,
        "attempts": [],
        "feedback_history": [],
        "messages": initial_messages(task) if mode == "feedback" else [],
        "created_at": utc_now(),
    }


def _load_experiment_tasks(
    project_root: Path,
    split: str,
    dataset_path: Path | None,
) -> tuple[list[dict[str, Any]], list[Path]]:
    if dataset_path is not None:
        expected = split if split in {"development", "heldout"} else None
        tasks = load_jsonl(dataset_path, expected_split=expected)
        return tasks, [dataset_path]
    return load_split_dataset(project_root, split)


def _stored_path(path: Path, project_root: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path.resolve())


def _state_path(states_dir: Path, task: dict[str, Any], mode: str, repeat_no: int, repeats: int) -> Path:
    split = safe_id(str(task.get("split", "unknown")))
    repeat_suffix = f"_r{repeat_no}" if repeats > 1 else ""
    return states_dir / f"{split}_{safe_id(task['id'])}_{mode}{repeat_suffix}.json"


def _has_final_row(path: Path, task_id: str, mode: str, repeat_no: int, split: str) -> bool:
    if not path.exists():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            row.get("task_id") == task_id
            and row.get("mode") == mode
            and int(row.get("repeat_no", 1)) == repeat_no
            and row.get("split", "development") == split
        ):
            return True
    return False


def _write_csv_summary(run_dir: Path, final_log: Path) -> None:
    rows = []
    if final_log.exists():
        for line in final_log.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _write_aggregate_summary(run_dir: Path, final_log: Path, checkpoints: list[int]) -> None:
    rows = []
    if final_log.exists():
        for line in final_log.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    aggregate: dict[str, Any] = {
        "tasks_completed": len(rows),
        "by_mode": {},
        "by_split": {},
        "by_repeat": {},
        "by_mode_and_split": {},
        "by_mode_split_repeat": {},
    }
    for mode_name in sorted({row["mode"] for row in rows}):
        mode_rows = [row for row in rows if row["mode"] == mode_name]
        aggregate["by_mode"][mode_name] = _aggregate_block(mode_rows, checkpoints)
    for split_name in sorted({str(row.get("split", "unknown")) for row in rows}):
        subset = [row for row in rows if str(row.get("split", "unknown")) == split_name]
        aggregate["by_split"][split_name] = _aggregate_block(subset, checkpoints)
    for repeat_no in sorted({int(row.get("repeat_no", 1)) for row in rows}):
        subset = [row for row in rows if int(row.get("repeat_no", 1)) == repeat_no]
        aggregate["by_repeat"][str(repeat_no)] = _aggregate_block(subset, checkpoints)
    for mode_name in sorted({str(row.get("mode", "unknown")) for row in rows}):
        for split_name in sorted({str(row.get("split", "unknown")) for row in rows}):
            subset = [
                row for row in rows
                if row.get("mode") == mode_name and row.get("split") == split_name
            ]
            if not subset:
                continue
            key = f"{mode_name}/{split_name}"
            aggregate["by_mode_and_split"][key] = _aggregate_block(subset, checkpoints)
            aggregate["by_mode_split_repeat"][key] = {}
            for repeat_no in sorted({int(row.get("repeat_no", 1)) for row in subset}):
                repeat_rows = [row for row in subset if int(row.get("repeat_no", 1)) == repeat_no]
                aggregate["by_mode_split_repeat"][key][str(repeat_no)] = _aggregate_block(repeat_rows, checkpoints)
    dump_json(run_dir / "aggregate.json", aggregate)


def _aggregate_block(rows: list[dict[str, Any]], checkpoints: list[int]) -> dict[str, Any]:
    block: dict[str, Any] = {"tasks": len(rows), "by_difficulty": {}}
    for k in checkpoints:
        block[f"solve@{k}_rate"] = round(
            sum(bool(row.get(f"solve@{k}")) for row in rows) / len(rows), 4
        ) if rows else None
        block[f"public_solve@{k}_rate"] = round(
            sum(bool(row.get(f"public_solve@{k}")) for row in rows) / len(rows), 4
        ) if rows else None
    for difficulty in sorted({str(row.get("difficulty", "unknown")) for row in rows}):
        subset = [row for row in rows if str(row.get("difficulty", "unknown")) == difficulty]
        block["by_difficulty"][difficulty] = {
            "tasks": len(subset),
            **{
                f"solve@{k}_rate": round(
                    sum(bool(row.get(f"solve@{k}")) for row in subset) / len(subset), 4
                ) if subset else None
                for k in checkpoints
            },
        }
    return block


def _with_case_ids(cases: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return [dict(case, case_id=case.get("case_id", f"{prefix}_{index:02d}")) for index, case in enumerate(cases, 1)]


def _public_view(payload: dict[str, Any]) -> dict[str, Any]:
    failed = []
    for case in payload.get("cases", []):
        if not case.get("passed"):
            failed.append({
                "case_id": case.get("case_id"),
                "status": _feedback_status(case.get("status")),
                "args": case.get("args"),
                "expected": case.get("expected"),
                "actual": case.get("actual"),
                "error_type": case.get("error_type"),
                "error": case.get("error"),
            })
    return {
        "passed": bool(payload.get("passed")),
        "passed_count": payload.get("passed_count", 0),
        "total_count": payload.get("total_count", 0),
        "failed_cases": failed,
        "peak_rss_kb": max((c.get("peak_rss_kb", 0) or 0 for c in payload.get("cases", [])), default=None),
    }


def _hidden_view(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": bool(payload.get("passed")),
        "passed_count": payload.get("passed_count", 0),
        "total_count": payload.get("total_count", 0),
        "failed_case_ids": [c.get("case_id") for c in payload.get("cases", []) if not c.get("passed")],
        "peak_rss_kb": max((c.get("peak_rss_kb", 0) or 0 for c in payload.get("cases", [])), default=None),
    }


def _feedback_status(status: str | None) -> str:
    return {
        "wrong_answer": "wrong_answer",
        "timeout": "timeout",
        "exception": "exception",
        "output_limit": "output_limit",
        "worker_error": "worker_error",
    }.get(status or "", status or "unknown")


def _evaluate_traced(
    telemetry: Telemetry,
    sandbox: DockerSandbox,
    code: str,
    function_name: str,
    cases: list[dict[str, Any]],
    split: str,
    attempt_no: int | None = None,
    mode: str | None = None,
    task_id: str | None = None,
    replay: bool = False,
) -> dict[str, Any]:
    is_hidden = split == "hidden"
    attributes: dict[str, Any] = {
        "tool.name": "docker_evaluator",
        "tool.split": split,
        "tool.tests_total": len(cases),
        "candidate.sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "attempt.no": attempt_no,
        "experiment.mode": mode,
        "task.id": task_id,
        "replay.execution": replay,
    }
    # Public test IDs are safe diagnostic metadata. For hidden evaluation,
    # retain only the count and failed IDs; do not enumerate the hidden suite.
    if not is_hidden:
        attributes["tool.test_ids"] = [case.get("case_id") for case in cases]
    with telemetry.span(f"evaluator.{split}", attributes) as span:
        started = time.perf_counter()
        try:
            result = sandbox.evaluate(code, function_name, cases)
        except SandboxError as exc:
            set_attributes(span, {
                "tool.status": "error",
                "tool.error": True,
                "tool.error_type": type(exc).__name__,
                "tool.error_message": str(exc)[:2000],
            })
            raise
        duration_ms = (time.perf_counter() - started) * 1000
        failed_ids = [case.get("case_id") for case in result.get("cases", []) if not case.get("passed")]
        span_attributes = {
            "tool.status": "ok",
            "tool.error": False,
            "tool.duration_ms": round(duration_ms, 3),
            "tool.tests_passed": result.get("passed_count", 0),
            "tool.tests_total": result.get("total_count", len(cases)),
            "tool.passed": bool(result.get("passed")),
            "tool.failed_case_ids": failed_ids,
            "tool.peak_rss_kb": max((c.get("peak_rss_kb", 0) or 0 for c in result.get("cases", [])), default=None),
        }
        if not is_hidden:
            span_attributes["output.failed_public_cases"] = [
                {
                    "case_id": c.get("case_id"),
                    "args": c.get("args"),
                    "expected": c.get("expected"),
                    "actual": c.get("actual"),
                    "status": c.get("status"),
                    "error": c.get("error"),
                }
                for c in result.get("cases", []) if not c.get("passed")
            ]
        # Hidden span deliberately contains no arguments, expected values, or actual outputs.
        set_attributes(span, span_attributes)
        return result


def run_experiment(
    project_root: Path,
    config: dict[str, Any],
    dataset_path: Path | None,
    mode: str,
    attempts: int,
    task_limit: int | None = None,
    resume_run: str | None = None,
    split: str = "development",
    repeats: int = 1,
) -> Path:
    if mode not in {"independent", "feedback", "both"}:
        raise ValueError("mode must be independent, feedback, or both")
    if split not in {"development", "heldout", "all"}:
        raise ValueError("split must be development, heldout, or all")
    if attempts < 1 or attempts > 10:
        raise ValueError("attempts must be between 1 and 10")
    if repeats < 1 or repeats > 10:
        raise ValueError("repeats must be between 1 and 10")

    config = dict(config)
    config["attempts"] = attempts
    config["repeats"] = repeats
    config["split"] = split
    tasks, dataset_paths = _load_experiment_tasks(project_root, split, dataset_path)
    if task_limit is not None:
        if task_limit < 1:
            raise ValueError("task_limit must be positive")
        tasks = tasks[:task_limit]
    if not tasks:
        raise ValueError("No tasks selected")

    dataset_hash = combined_dataset_hash(dataset_paths)
    modes = ["independent", "feedback"] if mode == "both" else [mode]
    config_for_hash = {k: v for k, v in config.items() if k not in {"run_id", "created_at"}}
    plan_for_hash = {
        "task_ids": [task["id"] for task in tasks],
        "task_splits": [task.get("split") for task in tasks],
        "modes": modes,
        "attempts": attempts,
        "repeats": repeats,
        "split": split,
    }
    config_hash = hashlib.sha256(
        json.dumps({"config": config_for_hash, "plan": plan_for_hash}, sort_keys=True).encode()
    ).hexdigest()
    run_id = resume_run or (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
    run_dir = project_root / "runs" / run_id
    states_dir = run_dir / "states"
    run_dir.mkdir(parents=True, exist_ok=bool(resume_run))
    states_dir.mkdir(parents=True, exist_ok=True)

    if resume_run:
        metadata_path = run_dir / "run.json"
        if not metadata_path.exists():
            raise ValueError(f"Cannot resume: {metadata_path} does not exist")
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if meta["config_hash"] != config_hash or meta["dataset_hash"] != dataset_hash:
            raise ValueError("Resume rejected: config, dataset, selected tasks, modes, repeats or attempt budget differs from original run")
        client_for_metadata = OllamaClient(config["ollama_base_url"], int(config["model_request_timeout_seconds"]))
        try:
            current_digest = client_for_metadata.model_digest(config["model"])
        except OllamaError as exc:
            raise OllamaError(f"Не удалось проверить локальную модель Ollama: {exc}") from exc
        if current_digest != meta.get("model_digest"):
            raise ValueError("Resume rejected: Ollama model digest changed since the original run")
    else:
        client_for_metadata = OllamaClient(config["ollama_base_url"], int(config["model_request_timeout_seconds"]))
        try:
            server_version = client_for_metadata.version().get("version")
            model_digest = client_for_metadata.model_digest(config["model"])
        except OllamaError as exc:
            raise OllamaError(f"Не удалось проверить Ollama/model. Убедитесь, что модель загружена: {exc}") from exc
        if not model_digest:
            raise OllamaError(
                f"Модель {config['model']!r} не найдена в Ollama. Выполните: ollama pull {config['model']}"
            )
        meta = {
            "run_id": run_id,
            "created_at": utc_now(),
            "provider": "ollama",
            "model": config["model"],
            "model_digest": model_digest,
            "ollama_version": server_version,
            "split": split,
            "dataset_paths": [_stored_path(path, project_root) for path in dataset_paths],
            "dataset_hash": dataset_hash,
            "config_hash": config_hash,
            "config": config,
            "task_ids": [task["id"] for task in tasks],
            "modes": modes,
            "attempt_budget": attempts,
            "repeats": repeats,
            "baseline": "independent",
            "comparison_mode": "feedback" if "feedback" in modes else None,
            "prompt_version": config.get("prompt_version", "unknown"),
            "dataset_version": config.get("dataset_version", "unknown"),
            "api_cost_usd": 0,
            "hardware_cost_usd": None,
            "escalation_implemented": False,
            "note": "Local inference; electricity and hardware depreciation are not measured.",
        }
        dump_json(run_dir / "run.json", meta)

    client = OllamaClient(config["ollama_base_url"], int(config["model_request_timeout_seconds"]))
    sandbox = DockerSandbox(config, project_root)
    sandbox.check_available()
    attempts_log = run_dir / "attempts.jsonl"
    final_log = run_dir / "results.jsonl"
    checkpoints = sorted({int(x) for x in config.get("checkpoints", [1, 5, 10]) if int(x) <= attempts} | {attempts})
    telemetry = Telemetry(run_dir, config)

    try:
        for repeat_no in range(1, repeats + 1):
            for mode_name in modes:
                for task_index, task in enumerate(tasks):
                    task_split = str(task.get("split", split))
                    if _has_final_row(final_log, task["id"], mode_name, repeat_no, task_split):
                        continue

                    task_started = time.perf_counter()
                    task_attributes = {
                        "run.id": run_id,
                        "task.id": task["id"],
                        "task.split": task_split,
                        "task.difficulty": task.get("difficulty"),
                        "task.prompt": task.get("prompt"),
                        "experiment.mode": mode_name,
                        "experiment.repeat_no": repeat_no,
                        "experiment.attempt_budget": attempts,
                        "model.name": config["model"],
                        "model.digest": meta.get("model_digest"),
                        "prompt.version": config.get("prompt_version"),
                        "dataset.version": config.get("dataset_version"),
                    }
                    with telemetry.span("task_execution", task_attributes) as task_span:
                        root_ids = span_ids(task_span)
                        state_path = _state_path(states_dir, task, mode_name, repeat_no, repeats)
                        with telemetry.span("state.read", {
                            "state.path": str(state_path.relative_to(project_root)),
                            "state.repeat_no": repeat_no,
                            "state.mode": mode_name,
                        }) as state_span:
                            state_was_loaded = bool(resume_run and state_path.exists())
                            if state_was_loaded:
                                state = json.loads(state_path.read_text(encoding="utf-8"))
                                if state["config_hash"] != config_hash or state["dataset_hash"] != dataset_hash:
                                    raise ValueError(f"State hash mismatch for {task['id']} / {mode_name} / repeat {repeat_no}")
                                attempt_records = state["attempts"]
                            else:
                                state = _new_state(task, mode_name, config_hash, dataset_hash, repeat_no)
                                attempt_records = []
                            set_attributes(state_span, {
                                "state.keys_read": sorted(state.keys()),
                                "state.previous_attempts": len(attempt_records),
                                "state.feedback_history_size": len(state.get("feedback_history", [])),
                                "state.messages_count": len(state.get("messages", [])),
                                "state.pending_candidate": bool(state.get("pending_candidate")),
                                "state.loaded_from_disk": state_was_loaded,
                                "state.initialized": not state_was_loaded,
                            })

                        if len(attempt_records) < attempts and not state.get("stopped_early"):
                            function_name = function_name_from_signature(task["function_signature"])
                            for attempt_no in range(len(attempt_records) + 1, attempts + 1):
                                pending = state.get("pending_candidate")
                                if pending and pending.get("attempt_no") == attempt_no:
                                    print(f"[{mode_name}] {task['id']} attempt {attempt_no}/{attempts}: resuming saved candidate ...", flush=True)
                                else:
                                    with telemetry.span("state.read", {
                                        "state.action": "prepare_model_input",
                                        "state.attempt_no": attempt_no,
                                        "state.mode": mode_name,
                                        "state.keys_read": ["messages"] if mode_name == "feedback" else ["task.prompt"],
                                        "state.feedback_history_size": len(state.get("feedback_history", [])),
                                        "state.messages_count": len(state.get("messages", [])) if mode_name == "feedback" else 2,
                                        "experiment.mode": mode_name,
                                        "task.id": task["id"],
                                    }) as input_state_span:
                                        messages = initial_messages(task) if mode_name == "independent" else state["messages"]
                                        set_attributes(input_state_span, {
                                            "state.message_roles": [message.get("role") for message in messages],
                                            "state.input_chars": sum(len(message.get("content", "")) for message in messages),
                                        })
                                    seed = attempt_seed(int(config["base_seed"]), task_index, attempt_no, repeat_no)
                                    options = {
                                        "temperature": float(config["temperature"]),
                                        "top_p": float(config["top_p"]),
                                        "top_k": int(config["top_k"]),
                                        "num_predict": int(config["num_predict"]),
                                        "num_ctx": int(config["num_ctx"]),
                                        "presence_penalty": float(config["presence_penalty"]),
                                        "repeat_penalty": float(config["repeat_penalty"]),
                                        "seed": seed,
                                    }
                                    print(f"[{mode_name}] {task['id']} repeat {repeat_no}/{repeats}, attempt {attempt_no}/{attempts}: calling {config['model']} ...", flush=True)
                                    with telemetry.span("attempt", {
                                        "attempt.no": attempt_no,
                                        "attempt.seed": seed,
                                        "attempt.mode": mode_name,
                                        "input.message_count": len(messages),
                                    }) as attempt_span:
                                        attempt_ids = span_ids(attempt_span)
                                        try:
                                            with telemetry.span("llm.generate", {
                                                "llm.provider": "ollama",
                                                "llm.model": config["model"],
                                                "llm.model_digest": meta.get("model_digest"),
                                                "llm.input_messages": messages,
                                                "llm.prompt_version": config.get("prompt_version"),
                                                "llm.seed": seed,
                                                "llm.cost_usd": 0.0,
                                                "llm.cost_source": "local_ollama_no_api_billing",
                                                "attempt.no": attempt_no,
                                                "experiment.mode": mode_name,
                                                "task.id": task["id"],
                                            }) as llm_span:
                                                model_result = _retry_model_call(client, config["model"], messages, options, config)
                                                llm_ids = span_ids(llm_span)
                                                set_attributes(llm_span, {
                                                    "llm.output": model_result.get("content", ""),
                                                    "llm.ttft_ms": model_result.get("ttft_ms"),
                                                    "llm.latency_ms": model_result.get("latency_ms"),
                                                    "llm.prompt_tokens": model_result.get("prompt_tokens"),
                                                    "llm.completion_tokens": model_result.get("completion_tokens"),
                                                    "llm.total_duration_ns": model_result.get("total_duration_ns"),
                                                    "llm.load_duration_ns": model_result.get("load_duration_ns"),
                                                    "llm.prompt_eval_duration_ns": model_result.get("prompt_eval_duration_ns"),
                                                    "llm.eval_duration_ns": model_result.get("eval_duration_ns"),
                                                    "llm.cost_usd": 0.0,
                                                })
                                        except OllamaError as exc:
                                            append_jsonl(attempts_log, {
                                                "event": "model_error", "at": utc_now(), "run_id": run_id,
                                                "task_id": task["id"], "split": task_split,
                                                "mode": mode_name, "repeat_no": repeat_no,
                                                "attempt_no": attempt_no, "trace_id": root_ids.get("trace_id"),
                                                "span_id": attempt_ids.get("span_id"), "error": str(exc),
                                            })
                                            with telemetry.span("state.write", {
                                                "state.action": "save_after_model_error",
                                                "state.keys_written": ["last_model_error_at"],
                                            }):
                                                state["last_model_error_at"] = utc_now()
                                                dump_json(state_path, state)
                                            print(f"  model error: {exc}", flush=True)
                                            break

                                        raw_response = model_result["content"]
                                        candidate_code = extract_code(raw_response, function_name)
                                        with telemetry.span("candidate.validate", {
                                            "candidate.input_code": candidate_code,
                                            "candidate.function": function_name,
                                            "attempt.no": attempt_no,
                                            "experiment.mode": mode_name,
                                            "task.id": task["id"],
                                        }) as validation_span:
                                            candidate_valid, candidate_error = validate_candidate(
                                                candidate_code, function_name, int(config["max_code_chars"])
                                            )
                                            set_attributes(validation_span, {
                                                "candidate.valid": candidate_valid,
                                                "candidate.validation_error": candidate_error,
                                            })

                                        pending = {
                                            "attempt_no": attempt_no,
                                            "seed": seed,
                                            "options": options,
                                            "model_result": model_result,
                                            "raw_response": raw_response,
                                            "candidate_code": candidate_code,
                                            "candidate_valid": candidate_valid,
                                            "validation_error": candidate_error,
                                            "source_trace_id": root_ids.get("trace_id"),
                                            "source_attempt_span_id": attempt_ids.get("span_id"),
                                            "source_llm_span_id": llm_ids.get("span_id"),
                                        }
                                        state["pending_candidate"] = pending
                                        with telemetry.span("state.write", {
                                            "state.action": "save_pending_candidate",
                                            "state.keys_written": ["pending_candidate"],
                                            "state.attempt_no": attempt_no,
                                            "state.pending_candidate_sha256": hashlib.sha256(candidate_code.encode("utf-8")).hexdigest(),
                                            "state.raw_response_chars": len(raw_response),
                                            "state.source_trace_id": root_ids.get("trace_id"),
                                            "state.source_attempt_span_id": attempt_ids.get("span_id"),
                                            "state.source_llm_span_id": llm_ids.get("span_id"),
                                        }):
                                            dump_json(state_path, state)

                                model_result = pending["model_result"]
                                raw = pending["raw_response"]
                                code = pending["candidate_code"]
                                valid = bool(pending["candidate_valid"])
                                validation_error = pending.get("validation_error")
                                seed = pending["seed"]
                                options = pending["options"]
                                start_exec = time.perf_counter()

                                with telemetry.span("attempt.evaluation", {
                                    "attempt.no": attempt_no,
                                    "experiment.mode": mode_name,
                                    "task.id": task["id"],
                                    "candidate.valid": valid,
                                }):
                                    if valid:
                                        public = _evaluate_traced(
                                            telemetry, sandbox, code, function_name,
                                            _with_case_ids(task["public_tests"], "public"), "public",
                                            attempt_no=attempt_no, mode=mode_name, task_id=task["id"],
                                        )
                                        hidden = _evaluate_traced(
                                            telemetry, sandbox, code, function_name,
                                            _with_case_ids(task["hidden_tests"], "hidden"), "hidden",
                                            attempt_no=attempt_no, mode=mode_name, task_id=task["id"],
                                        )
                                        public_view = _public_view(public)
                                        hidden_view = _hidden_view(hidden)
                                    else:
                                        public_view = {
                                            "passed": False, "passed_count": 0, "total_count": len(task["public_tests"]),
                                            "failed_cases": [{"case_id": "candidate_validation", "status": "invalid_code", "error": validation_error}],
                                        }
                                        hidden_view = {
                                            "passed": False, "passed_count": 0, "total_count": len(task["hidden_tests"]),
                                            "failed_case_ids": [],
                                        }
                                execution_ms = (time.perf_counter() - start_exec) * 1000

                                attempt_trace_id = root_ids.get("trace_id")
                                record = {
                                    "run_id": run_id,
                                    "at": utc_now(),
                                    "task_id": task["id"],
                                    "split": task_split,
                                    "difficulty": task.get("difficulty"),
                                    "provider": "ollama",
                                    "model": config["model"],
                                    "model_digest": meta.get("model_digest"),
                                    "mode": mode_name,
                                    "repeat_no": repeat_no,
                                    "attempt_no": attempt_no,
                                    "trace_id": attempt_trace_id,
                                    "task_span_id": root_ids.get("span_id"),
                                    "attempt_span_id": pending.get("source_attempt_span_id"),
                                    "llm_span_id": pending.get("source_llm_span_id"),
                                    "model_source_trace_id": pending.get("source_trace_id"),
                                    "candidate_resumed_from_previous_trace": bool(
                                        pending.get("source_trace_id") and pending.get("source_trace_id") != root_ids.get("trace_id")
                                    ),
                                    "seed": seed,
                                    "temperature": options["temperature"],
                                    "top_p": options["top_p"],
                                    "top_k": options["top_k"],
                                    "num_predict": options["num_predict"],
                                    "prompt_version": config.get("prompt_version"),
                                    "dataset_version": config.get("dataset_version"),
                                    "prompt_tokens": model_result.get("prompt_tokens"),
                                    "completion_tokens": model_result.get("completion_tokens"),
                                    "ttft_ms": round(model_result["ttft_ms"], 2) if model_result.get("ttft_ms") is not None else None,
                                    "provider_latency_ms": round(model_result["latency_ms"], 2),
                                    "model_total_duration_ns": model_result.get("total_duration_ns"),
                                    "model_load_duration_ns": model_result.get("load_duration_ns"),
                                    "model_prompt_eval_duration_ns": model_result.get("prompt_eval_duration_ns"),
                                    "model_eval_duration_ns": model_result.get("eval_duration_ns"),
                                    "execution_latency_ms": round(execution_ms, 2),
                                    "public_execution_latency_ms": round(public.get("container_elapsed_ms", 0), 2) if valid else 0,
                                    "hidden_execution_latency_ms": round(hidden.get("container_elapsed_ms", 0), 2) if valid else 0,
                                    "public_peak_rss_kb": public_view.get("peak_rss_kb"),
                                    "hidden_peak_rss_kb": hidden_view.get("peak_rss_kb"),
                                    "candidate_valid": valid,
                                    "validation_error": validation_error,
                                    "public_evaluated": valid,
                                    "hidden_evaluated": valid,
                                    "public_pass": bool(public_view.get("passed")),
                                    "public_passed_count": public_view.get("passed_count", 0),
                                    "public_total_count": public_view.get("total_count", 0),
                                    "public_failed_cases": public_view.get("failed_cases", []),
                                    "hidden_pass": bool(hidden_view.get("passed")),
                                    "hidden_passed_count": hidden_view.get("passed_count", 0),
                                    "hidden_total_count": hidden_view.get("total_count", 0),
                                    "hidden_failed_case_ids": hidden_view.get("failed_case_ids", []),
                                    "hidden_status": "evaluated" if valid else "not_run_invalid_candidate",
                                    "tool_error": False,
                                    "api_cost_usd": 0,
                                    "raw_response": raw,
                                    "candidate_code": code,
                                }
                                attempt_records.append(record)
                                append_attempt_once(attempts_log, record)

                                if mode_name == "feedback":
                                    with telemetry.span("feedback.compose", {
                                        "feedback.source": "public_tests_only",
                                        "feedback.attempt_no": attempt_no,
                                        "experiment.mode": mode_name,
                                        "task.id": task["id"],
                                    }) as feedback_span:
                                        feedback = public_feedback(task, public_view, attempt_no)
                                        set_attributes(feedback_span, {
                                            "feedback.output": feedback,
                                            "feedback.output_chars": len(feedback),
                                            "feedback.hidden_data_included": False,
                                        })
                                    state.setdefault("feedback_history", []).append(feedback)
                                    state.setdefault("messages", initial_messages(task))
                                    state["messages"].append({"role": "assistant", "content": raw})
                                    state["messages"].append({"role": "user", "content": feedback})
                                    if public_view.get("passed") and bool(config.get("stop_after_public_pass", False)):
                                        state["stopped_early"] = True
                                        state["stop_reason"] = "public_tests_passed"

                                state["attempts"] = attempt_records
                                state.pop("pending_candidate", None)
                                state_keys_written = ["attempts"]
                                if mode_name == "feedback":
                                    state_keys_written.extend(["feedback_history", "messages", "stopped_early", "stop_reason"])
                                with telemetry.span("state.write", {
                                    "state.action": "persist_attempt_result",
                                    "state.keys_written": state_keys_written,
                                    "state.keys_deleted": ["pending_candidate"],
                                    "state.attempt_no": attempt_no,
                                    "state.attempt_count": len(state.get("attempts", [])),
                                    "state.feedback_history_size": len(state.get("feedback_history", [])),
                                    "state.messages_count": len(state.get("messages", [])),
                                    "state.pending_candidate": bool(state.get("pending_candidate")),
                                    "state.last_attempt_candidate_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                                    "state.last_attempt_public_pass": bool(public_view.get("passed")),
                                    "state.last_attempt_hidden_pass": bool(hidden_view.get("passed")),
                                    "state.last_attempt_candidate_valid": valid,
                                    "experiment.mode": mode_name,
                                    "task.id": task["id"],
                                    "state.stopped_early": bool(state.get("stopped_early", False)),
                                    "state.stop_reason": state.get("stop_reason"),
                                }):
                                    dump_json(state_path, state)
                                print(
                                    f"  public {public_view.get('passed_count', 0)}/{public_view.get('total_count', 0)}; "
                                    f"hidden {hidden_view.get('passed_count', 0)}/{hidden_view.get('total_count', 0)}",
                                    flush=True,
                                )
                                if mode_name == "feedback" and state.get("stopped_early"):
                                    print(f"  Feedback stopped: {state['stop_reason']}", flush=True)
                                    break

                        completed = len(attempt_records) >= attempts or bool(state.get("stopped_early"))
                        task_summary_attributes = {
                            "task.attempts_completed": len(attempt_records),
                            "task.step_count": len(attempt_records),
                            "task.completed": completed,
                            "task.stop_reason": state.get("stop_reason"),
                        }
                        # Emit Solve@k only for checkpoints that were part of
                        # this run's actual budget. A 2-attempt pilot must not
                        # appear to have measured Solve@5 or Solve@10.
                        for checkpoint in checkpoints:
                            if len(attempt_records) >= checkpoint:
                                task_summary_attributes[f"task.solve_at_{checkpoint}"] = any(
                                    bool(item.get("hidden_pass"))
                                    for item in attempt_records[:checkpoint]
                                )
                                task_summary_attributes[f"task.public_solve_at_{checkpoint}"] = any(
                                    bool(item.get("public_pass"))
                                    for item in attempt_records[:checkpoint]
                                )
                        set_attributes(task_span, task_summary_attributes)
                        if completed:
                            final = {
                                "run_id": run_id,
                                "task_id": task["id"],
                                "split": task_split,
                                "difficulty": task.get("difficulty"),
                                "mode": mode_name,
                                "repeat_no": repeat_no,
                                "trace_id": root_ids.get("trace_id"),
                                "task_span_id": root_ids.get("span_id"),
                                "task_e2e_latency_ms": round((time.perf_counter() - task_started) * 1000, 2),
                                "stopped_early": bool(state.get("stopped_early", False)),
                                "stop_reason": state.get("stop_reason"),
                                **evaluate_summary(attempt_records, checkpoints),
                            }
                            append_jsonl(final_log, final)
                            checkpoint_text = ", ".join(
                                f"Solve@{checkpoint}={final.get(f'solve@{checkpoint}') }"
                                for checkpoint in checkpoints
                            )
                            print(
                                f"[{mode_name}] {task['id']} repeat {repeat_no}: {checkpoint_text}",
                                flush=True,
                            )

        _write_csv_summary(run_dir, final_log)
        _write_aggregate_summary(run_dir, final_log, checkpoints)
        from .metrics import build_metrics
        build_metrics(run_dir)
        print(f"Run finished or paused. Results directory: {run_dir}")
        return run_dir
    finally:
        telemetry.shutdown()
