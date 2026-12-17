from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from harness.dataset import (
    dataset_summary,
    load_jsonl,
    load_split_dataset,
    sha256_file,
    function_name_from_signature,
)
from harness.ollama_client import OllamaClient, OllamaError
from harness.sandbox import DockerSandbox, SandboxError
from harness.runner import run_experiment, utc_now, dump_json
from harness.replay import replay_attempt

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "default.json"


def load_config(path: Path) -> dict:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot load config {path}: {exc}") from exc
    required = [
        "model", "ollama_base_url", "temperature", "top_p", "top_k", "num_predict",
        "base_seed", "attempts", "model_request_timeout_seconds", "sandbox_image", "num_ctx", "presence_penalty", "repeat_penalty",
        "sandbox_memory", "sandbox_cpus", "sandbox_pids_limit", "per_test_timeout_seconds",
        "container_timeout_seconds", "max_code_chars", "model_retries", "keep_alive",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing config keys: {missing}")
    return config


def _load_selected_dataset(split: str, dataset_arg: str | None) -> tuple[list[dict], list[Path]]:
    if dataset_arg:
        path = (ROOT / dataset_arg).resolve() if not Path(dataset_arg).is_absolute() else Path(dataset_arg)
        expected = split if split in {"development", "heldout"} else None
        return load_jsonl(path, expected_split=expected), [path]
    return load_split_dataset(ROOT, split)


def cmd_validate(args: argparse.Namespace) -> int:
    tasks, paths = _load_selected_dataset(args.split, args.dataset)
    report = {
        "split": args.split,
        "datasets": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
        **dataset_summary(tasks),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_model_check(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    client = OllamaClient(config["ollama_base_url"], int(config["model_request_timeout_seconds"]))
    try:
        print("Ollama version:", client.version().get("version"))
        digest = client.model_digest(config["model"])
    except OllamaError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not digest:
        print(f"Model {config['model']} is missing. Run: ollama pull {config['model']}", file=sys.stderr)
        return 2
    print("Model:", config["model"])
    print("Digest:", digest)
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    tasks, _ = _load_selected_dataset(args.split, args.dataset)
    if args.task_limit:
        tasks = tasks[:args.task_limit]
    sandbox = DockerSandbox(config, ROOT)
    try:
        sandbox.check_available()
    except SandboxError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    report = {"created_at": utc_now(), "model": "reference_solution", "split": args.split, "tasks": []}
    for task in tasks:
        fn = function_name_from_signature(task["function_signature"])
        code = task["reference_solution"]
        pub = sandbox.evaluate(code, fn, _tag(task["public_tests"], "public"))
        hid = sandbox.evaluate(code, fn, _tag(task["hidden_tests"], "hidden"))
        row = {
            "task_id": task["id"],
            "split": task.get("split"),
            "public_pass": pub["passed"],
            "public_passed_count": pub["passed_count"],
            "public_total_count": pub["total_count"],
            "hidden_pass": hid["passed"],
            "hidden_passed_count": hid["passed_count"],
            "hidden_total_count": hid["total_count"],
        }
        report["tasks"].append(row)
        print(f"{task['id']}: public {pub['passed_count']}/{pub['total_count']}; hidden {hid['passed_count']}/{hid['total_count']}")
    report["all_reference_tests_pass"] = all(r["public_pass"] and r["hidden_pass"] for r in report["tasks"])
    output = ROOT / "runs" / f"smoke_{time.strftime('%Y%m%d_%H%M%S')}.json"
    dump_json(output, report)
    print("Smoke report:", output)
    return 0 if report["all_reference_tests_pass"] else 1


def _tag(cases: list[dict], prefix: str) -> list[dict]:
    return [dict(case, case_id=case.get("case_id", f"{prefix}_{index:02d}")) for index, case in enumerate(cases, 1)]


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    dataset_path = None
    if args.dataset:
        dataset_path = (ROOT / args.dataset).resolve() if not Path(args.dataset).is_absolute() else Path(args.dataset)
    attempts = args.attempts or int(config["attempts"])
    repeats = args.repeats or int(config.get("repeats", 1))
    try:
        run_dir = run_experiment(
            ROOT, config, dataset_path, args.mode, attempts,
            task_limit=args.task_limit, resume_run=args.resume,
            split=args.split, repeats=repeats,
        )
    except (OllamaError, SandboxError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print("Run directory:", run_dir)
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    try:
        result = replay_attempt(
            ROOT, args.run_id, args.task_id, args.mode,
            args.repeat, args.attempt, split=args.split,
        )
    except (OllamaError, SandboxError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM solvability harness for Qwen3.5 9B via Ollama")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="validate a dataset without calling model or Docker")
    validate.add_argument("--split", choices=["development", "heldout", "all"], default="development")
    validate.add_argument("--dataset", default=None, help="optional custom JSONL dataset")
    validate.set_defaults(func=cmd_validate)

    model_check = sub.add_parser("model-check", help="check Ollama server and local model digest")
    model_check.add_argument("--config", default=str(DEFAULT_CONFIG))
    model_check.set_defaults(func=cmd_model_check)

    smoke = sub.add_parser("smoke", help="run reference solutions through Docker sandbox")
    smoke.add_argument("--config", default=str(DEFAULT_CONFIG))
    smoke.add_argument("--split", choices=["development", "heldout", "all"], default="development")
    smoke.add_argument("--dataset", default=None, help="optional custom JSONL dataset")
    smoke.add_argument("--task-limit", type=int, default=2)
    smoke.set_defaults(func=cmd_smoke)

    run = sub.add_parser("run", help="run model experiment")
    run.add_argument("--config", default=str(DEFAULT_CONFIG))
    run.add_argument("--split", choices=["development", "heldout", "all"], default="development")
    run.add_argument("--dataset", default=None, help="optional custom JSONL dataset")
    run.add_argument("--mode", choices=["independent", "feedback", "both"], default="both")
    run.add_argument("--attempts", type=int, default=None)
    run.add_argument("--repeats", type=int, default=None)
    run.add_argument("--task-limit", type=int, default=None, help="limit task count for a pilot run")
    run.add_argument("--resume", type=str, default=None, help="resume an existing run_id")
    run.set_defaults(func=cmd_run)

    replay = sub.add_parser("replay", help="re-evaluate a saved attempt without calling the LLM")
    replay.add_argument("--run-id", required=True)
    replay.add_argument("--task-id", required=True)
    replay.add_argument("--mode", choices=["independent", "feedback"], required=True)
    replay.add_argument("--repeat", type=int, default=1)
    replay.add_argument("--attempt", type=int, required=True)
    replay.add_argument("--split", choices=["development", "heldout"], default=None)
    replay.set_defaults(func=cmd_replay)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    raise SystemExit(arguments.func(arguments))
