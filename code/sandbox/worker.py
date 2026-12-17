from __future__ import annotations

import contextlib
import io
import json
import math
import os
import resource
import sys
import time
import traceback
from typing import Any


class CappedText(io.StringIO):
    def __init__(self, cap: int = 4096):
        super().__init__()
        self.cap = cap
        self.truncated = False

    def write(self, text: str) -> int:
        remaining = self.cap - self.tell()
        if remaining <= 0:
            self.truncated = True
            return len(text)
        clipped = text[:remaining]
        super().write(clipped)
        if len(clipped) < len(text):
            self.truncated = True
        return len(text)


def set_limits(cpu_seconds: float) -> None:
    if hasattr(resource, "RLIMIT_CPU"):
        cpu_limit = max(1, math.ceil(cpu_seconds))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit + 1))

    if sys.platform.startswith("linux") and hasattr(resource, "RLIMIT_AS"):
        resource.setrlimit(
            resource.RLIMIT_AS,
            (400 * 1024 * 1024, 400 * 1024 * 1024),
        )

    if hasattr(resource, "RLIMIT_FSIZE"):
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))

    if hasattr(resource, "RLIMIT_NOFILE"):
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

    if hasattr(resource, "RLIMIT_CORE"):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def to_jsonable(value: Any) -> Any:
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, (str, int, float, bool)) for key in value):
            raise TypeError("dict result must have JSON-compatible scalar keys")
        return {str(key) if not isinstance(key, str) else key: to_jsonable(item) for key, item in value.items()}
    raise TypeError(f"result of type {type(value).__name__} is not JSON-serializable")


def main() -> int:
    if len(sys.argv) != 4:
        print(json.dumps({"ok": False, "error_type": "WorkerUsageError", "error": "expected candidate.py, function name and CPU limit"}))
        return 2
    candidate_path, function_name = sys.argv[1:3]
    cpu_seconds = float(sys.argv[3])
    try:
        payload = json.load(sys.stdin)
        args = payload.get("args")
        if not isinstance(args, list):
            raise ValueError("test case args must be a list")
        set_limits(cpu_seconds)
        stdout_capture, stderr_capture = CappedText(), CappedText()
        namespace: dict[str, Any] = {"__name__": "candidate"}
        started = time.perf_counter()
        with open(candidate_path, "r", encoding="utf-8") as source:
            code = source.read()
        with contextlib.redirect_stdout(stdout_capture), contextlib.redirect_stderr(stderr_capture):
            exec(compile(code, candidate_path, "exec"), namespace, namespace)
            function = namespace.get(function_name)
            if not callable(function):
                raise NameError(f"required function {function_name!r} is not callable")
            result = function(*args)
        elapsed_ms = (time.perf_counter() - started) * 1000
        output = {
            "ok": True,
            "value": to_jsonable(result),
            "elapsed_ms": elapsed_ms,
            "stdout": stdout_capture.getvalue(),
            "stderr": stderr_capture.getvalue(),
            "output_truncated": stdout_capture.truncated or stderr_capture.truncated,
            "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if hasattr(resource, "getrusage") else None,
        }
        print(json.dumps(output, ensure_ascii=False, allow_nan=False))
        return 0
    except BaseException as exc:
        output = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:2000],
            "traceback": traceback.format_exc(limit=5)[-4000:],
        }
        try:
            print(json.dumps(output, ensure_ascii=False))
        except Exception:
            print('{"ok":false,"error_type":"WorkerError","error":"could not serialize error"}')
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
