from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.metrics import build_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a PNG dashboard from a completed harness run")
    parser.add_argument("run_dir", type=Path, help="Path to runs/<run_id>")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        parser.error(f"Run directory does not exist: {run_dir}")

    metrics = build_metrics(run_dir)
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Install matplotlib to create dashboard.png: python3 -m pip install matplotlib") from exc

    overall = metrics["overall"]
    latency = overall["latency_ms"]
    rates = overall["rates"]
    costs = overall["cost_usd"]
    counts = overall["counts"]
    steps = overall["steps_per_task"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"KT4 observability dashboard — {run_dir.name}")

    latency_names = ["TTFT P50", "TTFT P95", "E2E P50", "E2E P95"]
    latency_values = [latency["ttft_p50"], latency["ttft_p95"], latency["e2e_p50"], latency["e2e_p95"]]
    axes[0, 0].bar(latency_names, [v or 0 for v in latency_values])
    axes[0, 0].set_title("Latency (ms)")
    axes[0, 0].tick_params(axis="x", rotation=20)

    cost_names = ["API / attempt", "API / solved task"]
    cost_values = [costs["api_cost_per_attempt"], costs["api_cost_per_solved_task"]]
    axes[0, 1].bar(cost_names, [v or 0 for v in cost_values])
    axes[0, 1].set_title("API cost (USD; local Ollama = 0)")
    axes[0, 1].tick_params(axis="x", rotation=20)
    axes[0, 1].text(
        0.02, 0.96, "Energy / hardware cost: not measured",
        transform=axes[0, 1].transAxes, va="top", fontsize=8,
    )

    rate_names = ["Failure rate", "Tool error rate"]
    rate_values = [rates["failure_rate"], rates["tool_error_rate"]]
    axes[0, 2].bar(rate_names, [v or 0 for v in rate_values])
    axes[0, 2].set_ylim(0, 1)
    axes[0, 2].set_title("Failure and tool-error rates")
    axes[0, 2].tick_params(axis="x", rotation=20)
    axes[0, 2].text(
        0.02, 0.96, "Escalation rate: N/A (not implemented)",
        transform=axes[0, 2].transAxes, va="top", fontsize=8,
    )

    count_names = ["Attempts", "Task executions", "Solved tasks", "Failed tasks", "Evaluator calls", "Evaluator errors"]
    count_values = [counts["attempts"], counts["completed_task_executions"], counts["solved_tasks"], counts["failed_tasks"], counts["evaluator_calls"], counts["evaluator_errors"]]
    axes[1, 0].bar(count_names, count_values)
    axes[1, 0].set_title("Run counts")
    axes[1, 0].tick_params(axis="x", rotation=25)

    step_names = ["Average steps/task", "P95 steps/task"]
    step_values = [steps["average"], steps["p95"]]
    axes[1, 1].bar(step_names, [v or 0 for v in step_values])
    axes[1, 1].set_title("Steps per task")
    axes[1, 1].tick_params(axis="x", rotation=15)

    axes[1, 2].axis("off")
    axes[1, 2].text(
        0.02, 0.95,
        "Metric definitions\n\n"
        "TTFT: first non-empty model text chunk\n"
        "E2E: task_execution root-span duration\n"
        "Failure: no hidden success within budget\n"
        "Tool error: ERROR evaluator spans / evaluator spans\n"
        "Steps: completed attempts per task execution\n\n"
        "See metrics.json for exact values, split/mode breakdowns and nulls.",
        va="top", fontsize=9, wrap=True,
    )

    fig.tight_layout()
    output = run_dir / "dashboard.png"
    fig.savefig(output, dpi=160, bbox_inches="tight")
    print(f"Dashboard: {output}")
    print(f"Metrics: {run_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
