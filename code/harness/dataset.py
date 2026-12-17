from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


class DatasetError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def combined_dataset_hash(paths: list[Path]) -> str:
    """Hash the ordered set of dataset files, including their names and bytes."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def function_name_from_signature(signature: str) -> str:
    match = re.match(r"^\s*([A-Za-z_]\w*)\s*\(", signature or "")
    if not match:
        raise DatasetError(f"Unsupported function signature: {signature!r}")
    return match.group(1)


def _read_jsonl_objects(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"Dataset file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise DatasetError(f"Expected a JSON object at {path}:{line_no}")
            rows.append(value)
    if not rows:
        raise DatasetError(f"Dataset is empty: {path}")
    return rows


def load_jsonl(path: str | Path, expected_split: str | None = None) -> list[dict[str, Any]]:
    path = Path(path)
    rows = _read_jsonl_objects(path)
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_no, task in enumerate(rows, start=1):
        _validate_task(task, path, line_no, expected_split)
        task_id = str(task["id"])
        if task_id in seen:
            raise DatasetError(f"Duplicate task id {task_id} at {path}:{line_no}")
        seen.add(task_id)
        tasks.append(task)
    return tasks


def load_heldout_dataset(prompts_path: str | Path, gold_path: str | Path) -> list[dict[str, Any]]:
    """Join the public prompt file with locked evaluator data by task ID.

    The prompt is always taken from prompts_path. Gold-side prompt text is not
    used as model input; evaluator-only fields are retained for host-side use.
    """
    prompts_path = Path(prompts_path)
    gold_path = Path(gold_path)
    prompt_rows = _read_jsonl_objects(prompts_path)
    gold_rows = _read_jsonl_objects(gold_path)

    prompts: dict[str, str] = {}
    for line_no, row in enumerate(prompt_rows, start=1):
        task_id = str(row.get("id", ""))
        prompt = row.get("prompt")
        if not task_id or task_id in prompts:
            raise DatasetError(f"Missing or duplicate prompt task id at {prompts_path}:{line_no}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise DatasetError(f"Empty prompt for {task_id} at {prompts_path}:{line_no}")
        prompts[task_id] = prompt

    gold: dict[str, dict[str, Any]] = {}
    for line_no, row in enumerate(gold_rows, start=1):
        task_id = str(row.get("id", ""))
        if not task_id or task_id in gold:
            raise DatasetError(f"Missing or duplicate gold task id at {gold_path}:{line_no}")
        gold[task_id] = row

    if prompts.keys() != gold.keys():
        missing_gold = sorted(prompts.keys() - gold.keys())
        missing_prompt = sorted(gold.keys() - prompts.keys())
        raise DatasetError(
            f"Heldout prompt/gold IDs differ; missing gold={missing_gold}, missing prompts={missing_prompt}"
        )

    tasks: list[dict[str, Any]] = []
    for task_id, prompt in prompts.items():
        task = dict(gold[task_id])
        task["prompt"] = prompt
        _validate_task(task, gold_path, len(tasks) + 1, "heldout")
        tasks.append(task)
    return tasks


def load_split_dataset(project_root: Path, split: str) -> tuple[list[dict[str, Any]], list[Path]]:
    """Load development, heldout, or both splits from the canonical project layout."""
    if split not in {"development", "heldout", "all"}:
        raise DatasetError("split must be development, heldout, or all")

    development_path = project_root / "data" / "development" / "eval_set_dev30_audited.jsonl"
    prompts_path = project_root / "data" / "heldout" / "eval_set_heldout20_prompts.jsonl"
    gold_path = project_root / "data" / "heldout" / "eval_set_heldout20_gold.locked.jsonl"

    tasks: list[dict[str, Any]] = []
    paths: list[Path] = []
    if split in {"development", "all"}:
        tasks.extend(load_jsonl(development_path, expected_split="development"))
        paths.append(development_path)
    if split in {"heldout", "all"}:
        tasks.extend(load_heldout_dataset(prompts_path, gold_path))
        paths.extend([prompts_path, gold_path])

    ids = [str(task["id"]) for task in tasks]
    if len(ids) != len(set(ids)):
        raise DatasetError("Task IDs are not unique across selected splits")
    return tasks, paths


def _validate_task(task: dict[str, Any], path: Path, line_no: int, expected_split: str | None) -> None:
    required = ("id", "prompt", "function_signature", "public_tests", "hidden_tests", "reference_solution")
    missing = [key for key in required if key not in task]
    if missing:
        raise DatasetError(f"Missing fields {missing} at {path}:{line_no}")
    if not isinstance(task["prompt"], str) or not task["prompt"].strip():
        raise DatasetError(f"Empty prompt at {path}:{line_no}")
    if task["reference_solution"] in task["prompt"]:
        raise DatasetError(f"Reference solution leaked into prompt for {task['id']}")
    function_name_from_signature(task["function_signature"])
    for key in ("public_tests", "hidden_tests"):
        cases = task[key]
        if not isinstance(cases, list) or not cases:
            raise DatasetError(f"{key} must be a non-empty list for {task['id']}")
        for index, case in enumerate(cases, start=1):
            if not isinstance(case, dict) or not isinstance(case.get("args"), list) or "expected" not in case:
                raise DatasetError(f"Malformed {key} case #{index} for {task['id']}")
    if expected_split and task.get("split") != expected_split:
        raise DatasetError(
            f"Expected split={expected_split!r}, got {task.get('split')!r} for {task['id']}"
        )


def dataset_summary(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    difficulties: dict[str, int] = {}
    for task in tasks:
        level = str(task.get("difficulty", "unknown"))
        difficulties[level] = difficulties.get(level, 0) + 1
    return {
        "tasks": len(tasks),
        "public_tests": sum(len(t["public_tests"]) for t in tasks),
        "hidden_tests": sum(len(t["hidden_tests"]) for t in tasks),
        "difficulty": difficulties,
        "splits": sorted({str(t.get("split", "unknown")) for t in tasks}),
    }
