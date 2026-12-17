from __future__ import annotations

import argparse
import json
import math
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WORKER = os.environ.get("HARNESS_WORKER_PATH", "/opt/harness/worker.py")


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_one(candidate: Path, function_name: str, args: list[Any], timeout: float, output_limit: int) -> dict[str, Any]:
    command = [sys.executable, WORKER, str(candidate), function_name, str(timeout)]
    start = time.perf_counter()
    payload = json.dumps({"args": args}, ensure_ascii=False).encode("utf-8")
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env={"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1", "HOME": "/tmp"},
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        process.stdin.write(payload)
        process.stdin.close()
    except BrokenPipeError:
        pass

    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    captured = bytearray()
    deadline = start + timeout
    over_limit = False
    try:
        while selector.get_map():
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                _kill_process_group(process.pid)
                process.wait(timeout=2)
                return {"status": "timeout", "elapsed_ms": (time.perf_counter() - start) * 1000}
            events = selector.select(min(0.1, remaining))
            for key, _ in events:
                chunk = os.read(key.fd, 8192)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                if len(captured) + len(chunk) > output_limit:
                    over_limit = True
                    _kill_process_group(process.pid)
                    break
                captured.extend(chunk)
            if over_limit:
                break
            if process.poll() is not None:
                try:
                    _kill_process_group(process.pid)
                except ProcessLookupError:
                    pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _kill_process_group(process.pid)
            process.wait(timeout=2)
    finally:
        selector.close()
        process.stdout.close()
        if process.poll() is None:
            try:
                _kill_process_group(process.pid)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)

    elapsed_ms = (time.perf_counter() - start) * 1000
    if over_limit:
        return {"status": "output_limit", "elapsed_ms": elapsed_ms}
    output = captured.decode("utf-8", errors="replace")
    lines = [line for line in output.splitlines() if line.strip()]
    parsed = None
    for line in reversed(lines):
        try:
            parsed = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(parsed, dict):
        return {
            "status": "worker_error",
            "error": output[-2000:] or "worker returned no JSON",
            "exit_code": process.returncode,
            "elapsed_ms": elapsed_ms,
        }
    if not parsed.get("ok"):
        return {
            "status": "exception",
            "error_type": parsed.get("error_type"),
            "error": parsed.get("error"),
            "traceback": parsed.get("traceback"),
            "elapsed_ms": elapsed_ms,
        }
    return {
        "status": "ok",
        "actual": parsed.get("value"),
        "elapsed_ms": elapsed_ms,
        "function_elapsed_ms": parsed.get("elapsed_ms"),
        "peak_rss_kb": parsed.get("peak_rss_kb"),
        "stdout": parsed.get("stdout", "")[:1000],
        "stderr": parsed.get("stderr", "")[:1000],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--function", required=True)
    parser.add_argument("--per-test-timeout", type=float, default=3.0)
    parser.add_argument("--output-limit", type=int, default=131072)
    args = parser.parse_args()

    candidate = Path(args.candidate)
    if not candidate.is_file():
        print(json.dumps({"ok": False, "error": "candidate file not found"}))
        return 2
    try:
        cases = json.load(sys.stdin)
        if not isinstance(cases, list):
            raise ValueError("stdin payload must be a JSON array")
        for case in cases:
            if not isinstance(case, dict) or not isinstance(case.get("args"), list):
                raise ValueError("each test case must contain args[]")
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"invalid cases payload: {exc}"}))
        return 2

    results = []
    for index, case in enumerate(cases, start=1):
        result = run_one(candidate, args.function, case["args"], args.per_test_timeout, args.output_limit)
        result["case_id"] = case.get("case_id", f"case_{index:02d}")
        result["case_id"] = case.get("case_id", f"case_{index:02d}")
        result["args"] = case.get("args")
        results.append(result)

    output = {
        "ok": True,
        "total_count": len(results),
        "elapsed_ms": sum(item.get("elapsed_ms", 0) for item in results),
        "cases": results,
    }
    print(json.dumps(output, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
