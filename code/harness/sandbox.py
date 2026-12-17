from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any


def same_value(actual: Any, expected: Any) -> bool:
    """Strict recursive comparison; in particular True is not equal to 1."""
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(same_value(a, e) for a, e in zip(actual, expected))
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(same_value(actual[k], expected[k]) for k in actual)
    return actual == expected


class SandboxError(RuntimeError):
    pass


class DockerSandbox:
    def __init__(self, config: dict[str, Any], project_root: Path):
        self.config = config
        self.project_root = project_root
        self.image = config["sandbox_image"]

    def check_available(self) -> None:
        if shutil.which("docker") is None:
            raise SandboxError("Docker CLI не найден. Установите и запустите Docker Desktop, затем повторите команду.")
        result = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=15)
        if result.returncode != 0:
            raise SandboxError("Docker daemon недоступен. Запустите Docker Desktop.\n" + (result.stderr or result.stdout)[-2000:])
        image = subprocess.run(["docker", "image", "inspect", self.image], capture_output=True, text=True)
        if image.returncode != 0:
            raise SandboxError(
                f"Образ {self.image!r} не найден. Соберите его командой: "
                f"docker build -t {self.image} sandbox"
            )

    def evaluate(self, code: str, function_name: str, tests: list[dict[str, Any]]) -> dict[str, Any]:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="qwen-harness-") as temp_dir:
            job = Path(temp_dir)
            (job / "candidate.py").write_text(code, encoding="utf-8")
            cases = [
                {"case_id": case.get("case_id", f"case_{index:02d}"), "args": case["args"]}
                for index, case in enumerate(tests, start=1)
            ]
            container_name = "qwen-harness-" + uuid.uuid4().hex[:12]
            command = [
                "docker", "run", "--rm", "-i", "--name", container_name,
                "--network", "none",
                "--read-only",
                "--memory", str(self.config["sandbox_memory"]),
                "--memory-swap", str(self.config["sandbox_memory"]),
                "--cpus", str(self.config["sandbox_cpus"]),
                "--pids-limit", str(self.config["sandbox_pids_limit"]),
                "--security-opt", "no-new-privileges=true",
                "--cap-drop", "ALL",
                "--user", "65532:65532",
                "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m",
                "--mount", f"type=bind,src={job.resolve()},dst=/job,readonly",
                "--workdir", "/job",
                "--env", "PYTHONDONTWRITEBYTECODE=1",
                "--env", "HOME=/tmp",
                self.image,
                "--candidate", "/job/candidate.py",
                "--function", function_name,
                "--per-test-timeout", str(self.config["per_test_timeout_seconds"]),
                "--output-limit", str(self.config["sandbox_output_limit_bytes"]),
            ]
            try:
                result = subprocess.run(
                    command,
                    input=json.dumps(cases, ensure_ascii=False),
                    capture_output=True,
                    text=True,
                    timeout=float(self.config["container_timeout_seconds"]),
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, text=True, timeout=10)
                raise SandboxError("Превышено общее время выполнения evaluator-контейнера.") from exc
            if result.returncode != 0:
                message = (result.stderr or result.stdout or f"docker exit code {result.returncode}")[-4000:]
                raise SandboxError(f"Ошибка sandbox-контейнера: {message}")
            try:
                payload = json.loads(result.stdout)
            except json.JSONDecodeError as exc:
                raise SandboxError(f"Evaluator вернул некорректный JSON: {result.stdout[-2000:]}") from exc
            if not payload.get("ok"):
                raise SandboxError(f"Evaluator error: {payload.get('error')}")
            sandbox_cases = payload.get("cases", [])
            if len(sandbox_cases) != len(tests):
                raise SandboxError("Evaluator returned a different number of case results than requested")
            passed_count = 0
            enriched_cases = []
            for source_case, result_case in zip(tests, sandbox_cases):
                enriched = dict(result_case)
                enriched["args"] = source_case["args"]
                enriched["expected"] = source_case["expected"]
                if result_case.get("status") == "ok" and same_value(result_case.get("actual"), source_case["expected"]):
                    enriched["status"] = "passed"
                    enriched["passed"] = True
                    passed_count += 1
                elif result_case.get("status") == "ok":
                    enriched["status"] = "wrong_answer"
                    enriched["passed"] = False
                else:
                    enriched["passed"] = False
                enriched_cases.append(enriched)
            payload["cases"] = enriched_cases
            payload["passed_count"] = passed_count
            payload["total_count"] = len(tests)
            payload["passed"] = passed_count == len(tests)
            payload["container_elapsed_ms"] = (time.perf_counter() - started) * 1000
            return payload
