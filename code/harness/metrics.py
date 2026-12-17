from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any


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


def _percentile(values: list[float], percentile: float) -> float | None:
    values = sorted(float(value) for value in values if value is not None and math.isfinite(float(value)))
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 3)
    position = (len(values) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(values[lower], 3)
    weight = position - lower
    return round(values[lower] * (1 - weight) + values[upper] * weight, 3)


def _metric_block(attempts: list[dict[str, Any]], results: list[dict[str, Any]], spans: list[dict[str, Any]]) -> dict[str, Any]:
    llm_spans = [row for row in spans if row.get("span_name") == "llm.generate"]
    task_spans = [
        row for row in spans
        if row.get("span_name") == "task_execution"
        and row.get("attributes", {}).get("task.completed", True)
    ]
    ttft = [
        row.get("attributes", {}).get("llm.ttft_ms")
        for row in llm_spans
        if row.get("attributes", {}).get("llm.ttft_ms") is not None
    ]
    e2e = [row.get("duration_ms") for row in task_spans if row.get("duration_ms") is not None]
    root_steps = [
        float(row.get("attributes", {}).get("task.step_count"))
        for row in task_spans
        if row.get("attributes", {}).get("task.step_count") is not None
    ]
    steps = root_steps or [float(row.get("attempts_completed", 0)) for row in results]
    solved = [row for row in results if row.get("first_hidden_pass_attempt") is not None]
    completed_attempts = len(llm_spans) if llm_spans else len(attempts)
    total_api_cost = sum(
        float(row.get("attributes", {}).get("llm.cost_usd", 0) or 0)
        for row in llm_spans
    ) if llm_spans else sum(float(row.get("api_cost_usd", 0) or 0) for row in attempts)
    evaluator_spans = [
        row for row in spans
        if str(row.get("span_name", "")).startswith("evaluator.")
        and not row.get("attributes", {}).get("replay.execution", False)
    ]
    error_spans = [row for row in evaluator_spans if row.get("status") == "error"]
    tool_error_rate = len(error_spans) / len(evaluator_spans) if evaluator_spans else None
    failures = [row for row in results if row.get("first_hidden_pass_attempt") is None]
    return {
        "counts": {
            "attempts": completed_attempts,
            "completed_task_executions": len(results),
            "solved_tasks": len(solved),
            "failed_tasks": len(failures),
            "evaluator_calls": len(evaluator_spans),
            "evaluator_errors": len(error_spans),
        },
        "latency_ms": {
            "ttft_p50": _percentile(ttft, 50),
            "ttft_p95": _percentile(ttft, 95),
            "e2e_p50": _percentile(e2e, 50),
            "e2e_p95": _percentile(e2e, 95),
        },
        "cost_usd": {
            "api_cost_total": round(total_api_cost, 6),
            "api_cost_per_attempt": round(total_api_cost / completed_attempts, 6) if completed_attempts else None,
            "api_cost_per_solved_task": round(total_api_cost / len(solved), 6) if solved else None,
            "hardware_cost": None,
        },
        "rates": {
            "failure_rate": round(len(failures) / len(results), 6) if results else None,
            "tool_error_rate": round(tool_error_rate, 6) if tool_error_rate is not None else None,
            "escalation_rate": None,
            "escalation_rate_note": "N/A: no escalation mechanism is implemented.",
        },
        "steps_per_task": {
            "average": round(statistics.mean(steps), 3) if steps else None,
            "p95": _percentile(steps, 95),
        },
    }


def build_metrics(run_dir: Path) -> dict[str, Any]:
    attempts = _read_jsonl(run_dir / "attempts.jsonl")
    results = _read_jsonl(run_dir / "results.jsonl")
    spans = _read_jsonl(run_dir / "telemetry.jsonl")
    metrics: dict[str, Any] = {
        "run_id": run_dir.name,
        "generated_from": ["telemetry.jsonl", "attempts.jsonl", "results.jsonl"],
        "metric_sources": {
            "ttft": "llm.generate span attribute llm.ttft_ms",
            "e2e": "task_execution span duration_ms",
            "cost": "llm.generate span attribute llm.cost_usd",
            "tool_error_rate": "evaluator.* span status",
            "steps": "task_execution span attribute task.step_count",
            "failure_rate": "results.jsonl hidden solve outcome",
        },
        "overall": _metric_block(attempts, results, spans),
        "by_mode": {},
        "by_split": {},
        "by_mode_and_split": {},
        "notes": {
            "api_cost": "Local Ollama inference has no API billing; measured electricity and hardware amortization are not included.",
            "escalation_rate": "Not measured because operator/model escalation is not implemented.",
            "e2e_latency": "Computed from task_execution span durations recorded in telemetry.jsonl.",
        },
    }
    modes = sorted({str(row.get("mode", "unknown")) for row in attempts})
    splits = sorted({str(row.get("split", "unknown")) for row in attempts})

    # Child spans do not repeat task.split: resolve it through the root trace.
    # This keeps split-level TTFT and evaluator metrics complete without
    # duplicating task metadata on every span.
    split_by_trace = {
        row.get("trace_id"): row.get("attributes", {}).get("task.split")
        for row in spans
        if row.get("span_name") == "task_execution" and row.get("trace_id")
    }

    def belongs_to_split(span: dict[str, Any], split_name: str) -> bool:
        attributes = span.get("attributes", {})
        direct_split = attributes.get("task.split")
        if direct_split is not None:
            return direct_split == split_name
        return split_by_trace.get(span.get("trace_id")) == split_name

    for mode in modes:
        metrics["by_mode"][mode] = _metric_block(
            [row for row in attempts if row.get("mode") == mode],
            [row for row in results if row.get("mode") == mode],
            [row for row in spans if row.get("attributes", {}).get("experiment.mode") == mode],
        )
    for split in splits:
        metrics["by_split"][split] = _metric_block(
            [row for row in attempts if row.get("split") == split],
            [row for row in results if row.get("split") == split],
            [row for row in spans if belongs_to_split(row, split)],
        )
    for mode in modes:
        for split in splits:
            key = f"{mode}/{split}"
            metrics["by_mode_and_split"][key] = _metric_block(
                [row for row in attempts if row.get("mode") == mode and row.get("split") == split],
                [row for row in results if row.get("mode") == mode and row.get("split") == split],
                [
                    row for row in spans
                    if row.get("attributes", {}).get("experiment.mode") == mode
                    and belongs_to_split(row, split)
                ],
            )
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
