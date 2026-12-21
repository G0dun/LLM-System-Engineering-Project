from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import function_name_from_signature, load_jsonl, load_split_dataset
from .prompts import extract_code, validate_candidate
from .runner import _evaluate_traced, _hidden_view, _public_view, append_jsonl
from .sandbox import DockerSandbox
from .telemetry import Telemetry, set_attributes, span_ids


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def replay_attempt(
    project_root: Path,
    run_id: str,
    task_id: str,
    mode: str,
    repeat_no: int,
    attempt_no: int,
    split: str | None = None,
) -> dict[str, Any]:
    """Re-evaluate a saved model response/candidate without making an LLM call."""
    run_dir = project_root / "runs" / run_id
    metadata_path = run_dir / "run.json"
    if not metadata_path.is_file():
        raise ValueError(f"Unknown run_id or missing run metadata: {run_id}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    records = _read_jsonl(run_dir / "attempts.jsonl")
    matching = [
        row for row in records
        if row.get("task_id") == task_id
        and row.get("mode") == mode
        and int(row.get("repeat_no", 1)) == repeat_no
        and int(row.get("attempt_no", -1)) == attempt_no
        and row.get("event") != "model_error"
        and (split is None or row.get("split") == split)
    ]
    if len(matching) != 1:
        raise ValueError(
            f"Expected exactly one saved attempt for {task_id}/{mode}/r{repeat_no}/a{attempt_no}; found {len(matching)}"
        )
    source = matching[0]
    source_split = str(source.get("split", split or metadata.get("split", "development")))

    stored_paths = metadata.get("dataset_paths", [])
    if stored_paths and len(stored_paths) == 1:
        tasks = load_jsonl(project_root / stored_paths[0], expected_split=source_split)
    else:
        tasks, _ = load_split_dataset(project_root, source_split)
    task = next((item for item in tasks if item["id"] == task_id), None)
    if task is None:
        raise ValueError(f"Task {task_id} was not found in split {source_split}")

    saved_code = source.get("candidate_code")
    raw_response = source.get("raw_response")
    config = metadata.get("config", {})
    max_code_chars = int(config.get("max_code_chars", 30000))
    function_name = function_name_from_signature(task["function_signature"])
    # Replay the exact candidate that was originally evaluated. Raw response is
    # retained as provenance and used only for older records without candidate_code.
    if isinstance(saved_code, str):
        code = saved_code
        reconstructed_from_response = False
    elif isinstance(raw_response, str) and raw_response:
        code = extract_code(raw_response, function_name)
        reconstructed_from_response = True
    else:
        raise ValueError("The saved attempt contains neither candidate_code nor raw_response")
    run_config = dict(config)
    run_config.setdefault("phoenix", {"enabled": False})
    telemetry = Telemetry(run_dir, run_config)
    sandbox = DockerSandbox(config, project_root)

    replay_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    result_record: dict[str, Any] = {
        "replay_id": replay_id,
        "run_id": run_id,
        "task_id": task_id,
        "split": source_split,
        "mode": mode,
        "repeat_no": repeat_no,
        "attempt_no": attempt_no,
        "source_trace_id": source.get("trace_id"),
        "source_llm_span_id": source.get("llm_span_id"),
        "llm_call_made": False,
        "raw_response_sha256": hashlib.sha256(str(raw_response or "").encode()).hexdigest(),
        "candidate_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "candidate_reconstructed_from_raw_response": reconstructed_from_response,
        "candidate_matches_saved_code": code == saved_code if isinstance(saved_code, str) else None,
    }

    try:
        sandbox.check_available()
        with telemetry.span("replay_execution", {
            "replay.id": replay_id,
            "replay.source_run_id": run_id,
            "replay.source_trace_id": source.get("trace_id"),
            "replay.source_task_id": task_id,
            "replay.source_mode": mode,
            "replay.source_repeat_no": repeat_no,
            "replay.source_attempt_no": attempt_no,
            "replay.llm_call_made": False,
            "replay.raw_response": raw_response or "",
            "replay.candidate_code": code,
            "replay.candidate_reconstructed_from_raw_response": reconstructed_from_response,
        }) as root_span:
            root = span_ids(root_span)
            valid, validation_error = validate_candidate(code, function_name, max_code_chars)
            with telemetry.span("candidate.validate", {
                "candidate.sha256": result_record["candidate_sha256"],
                "candidate.function": function_name,
                "candidate.source": "saved_attempt.candidate_code" if not reconstructed_from_response else "reconstructed_from_raw_response",
                "replay.llm_call_made": False,
            }) as validation_span:
                set_attributes(validation_span, {
                    "candidate.valid": valid,
                    "candidate.validation_error": validation_error,
                })

            if valid:
                public = _evaluate_traced(
                    telemetry, sandbox, code, function_name,
                    [{**case, "case_id": case.get("case_id", f"public_{i:02d}")} for i, case in enumerate(task["public_tests"], 1)],
                    "public", attempt_no=attempt_no, mode=mode, task_id=task_id, replay=True,
                )
                hidden = _evaluate_traced(
                    telemetry, sandbox, code, function_name,
                    [{**case, "case_id": case.get("case_id", f"hidden_{i:02d}")} for i, case in enumerate(task["hidden_tests"], 1)],
                    "hidden", attempt_no=attempt_no, mode=mode, task_id=task_id, replay=True,
                )
                public_view = _public_view(public)
                hidden_view = _hidden_view(hidden)
            else:
                public_view = {"passed": False, "passed_count": 0, "total_count": len(task["public_tests"]), "failed_cases": []}
                hidden_view = {"passed": False, "passed_count": 0, "total_count": len(task["hidden_tests"]), "failed_case_ids": []}

            result_record.update({
                "replay_trace_id": root.get("trace_id"),
                "replay_span_id": root.get("span_id"),
                "candidate_valid": valid,
                "validation_error": validation_error,
                "public_pass": public_view["passed"],
                "public_passed_count": public_view["passed_count"],
                "public_total_count": public_view["total_count"],
                "hidden_pass": hidden_view["passed"],
                "hidden_passed_count": hidden_view["passed_count"],
                "hidden_total_count": hidden_view["total_count"],
                "hidden_failed_case_ids": hidden_view.get("failed_case_ids", []),
            })
            set_attributes(root_span, {
                "replay.public_pass": public_view["passed"],
                "replay.hidden_pass": hidden_view["passed"],
                "replay.candidate_valid": valid,
            })

        append_jsonl(run_dir / "replays.jsonl", result_record)
        return result_record
    finally:
        telemetry.shutdown()
