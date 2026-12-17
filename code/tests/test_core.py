from __future__ import annotations

import json
import os
import copy
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.dataset import load_jsonl, dataset_summary, load_heldout_dataset, load_split_dataset
from harness.prompts import extract_code, validate_candidate, public_feedback
from harness.ollama_client import OllamaClient
from harness.sandbox import DockerSandbox
from harness.sandbox import same_value
from harness.runner import attempt_seed, run_experiment, _evaluate_traced
from harness.telemetry import Telemetry
from harness.metrics import build_metrics
from harness.replay import replay_attempt


class DatasetTests(unittest.TestCase):
    def test_development_dataset_loads(self):
        tasks = load_jsonl(ROOT / "data/development/eval_set_dev30_audited.jsonl", expected_split="development")
        summary = dataset_summary(tasks)
        self.assertEqual(summary["tasks"], 30)
        self.assertEqual(summary["public_tests"], 120)
        self.assertEqual(summary["hidden_tests"], 244)

    def test_dataset_has_unique_task_ids(self):
        tasks = load_jsonl(ROOT / "data/development/eval_set_dev30_audited.jsonl")
        ids = [task["id"] for task in tasks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_heldout_prompts_are_joined_with_locked_gold_by_id(self):
        prompts = ROOT / "data/heldout/eval_set_heldout20_prompts.jsonl"
        gold = ROOT / "data/heldout/eval_set_heldout20_gold.locked.jsonl"
        tasks = load_heldout_dataset(prompts, gold)
        self.assertEqual(len(tasks), 20)
        self.assertTrue(all(task["split"] == "heldout" for task in tasks))
        prompt_rows = {row["id"]: row["prompt"] for row in (json.loads(x) for x in prompts.read_text().splitlines())}
        self.assertEqual(tasks[0]["prompt"], prompt_rows[tasks[0]["id"]])

    def test_all_split_contains_50_unique_tasks(self):
        tasks, paths = load_split_dataset(ROOT, "all")
        self.assertEqual(len(tasks), 50)
        self.assertEqual(len({task["id"] for task in tasks}), 50)
        self.assertEqual(len(paths), 3)


class PromptTests(unittest.TestCase):
    def test_extract_markdown_code(self):
        raw = "Here is the solution:\n```python\ndef solve(x):\n    return x + 1\n```"
        self.assertEqual(extract_code(raw).strip(), "def solve(x):\n    return x + 1")

    def test_extract_plain_code(self):
        code = "def solve(x):\n    return x"
        self.assertEqual(extract_code(code).strip(), code)

    def test_extract_prefers_block_with_required_function(self):
        raw = "```python\nprint('example')\n```\n```python\ndef solve(x):\n    return x + 1\n```"
        self.assertIn("def solve", extract_code(raw, "solve"))

    def test_validate_function_exists(self):
        self.assertEqual(validate_candidate("def solve(x): return x\n", "solve", 1000), (True, None))
        valid, error = validate_candidate("def other(x): return x\n", "solve", 1000)
        self.assertFalse(valid)
        self.assertIn("solve", error)

    def test_reject_syntax_error(self):
        valid, error = validate_candidate("def solve(:\n pass", "solve", 1000)
        self.assertFalse(valid)
        self.assertIn("SyntaxError", error)

    def test_public_feedback_only_uses_public_results(self):
        task = {"id": "T", "hidden_tests": [{"args": [999], "expected": "secret"}]}
        public_eval = {
            "passed": False,
            "failed_cases": [{"case_id": "public_01", "status": "wrong_answer", "args": [1], "expected": 2, "actual": 3}],
        }
        feedback = public_feedback(task, public_eval, 1)
        self.assertIn("public_01", feedback)
        self.assertNotIn("secret", feedback)
        self.assertNotIn("999", feedback)


class OllamaClientTests(unittest.TestCase):
    def test_chat_uses_streaming_api_and_records_usage_and_ttft(self):
        received = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                received["path"] = self.path
                received["payload"] = json.loads(self.rfile.read(length))
                chunks = [
                    {"message": {"role": "assistant", "content": "def solve(x): "}, "done": False},
                    {
                        "message": {"role": "assistant", "content": "return x"},
                        "done": True,
                        "prompt_eval_count": 12,
                        "eval_count": 8,
                        "total_duration": 123456,
                        "load_duration": 1234,
                        "prompt_eval_duration": 12345,
                        "eval_duration": 67890,
                    },
                ]
                body = b"".join(json.dumps(chunk).encode() + b"\n" for chunk in chunks)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = OllamaClient(f"http://127.0.0.1:{server.server_port}", 5)
            result = client.chat(
                "qwen3.5:9b", [{"role": "user", "content": "test"}],
                {"temperature": 0.2, "seed": 7}, False, "10m",
            )
        finally:
            server.shutdown()
            thread.join(timeout=2)
            server.server_close()
        self.assertEqual(received["path"], "/api/chat")
        self.assertTrue(received["payload"]["stream"])
        self.assertFalse(received["payload"]["think"])
        self.assertEqual(received["payload"]["model"], "qwen3.5:9b")
        self.assertEqual(result["content"], "def solve(x): return x")
        self.assertEqual(result["prompt_tokens"], 12)
        self.assertEqual(result["completion_tokens"], 8)
        self.assertGreaterEqual(result["ttft_ms"], 0)
        self.assertGreaterEqual(result["latency_ms"], result["ttft_ms"])
        self.assertEqual(result["load_duration_ns"], 1234)


class TelemetryAndMetricsTests(unittest.TestCase):
    def test_disabled_telemetry_still_writes_local_structured_spans(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            telemetry = Telemetry(Path(temp_dir), {"phoenix": {"enabled": False}})
            with telemetry.span("task_execution", {"task.id": "T01", "task.split": "development"}):
                with telemetry.span("llm.generate", {"llm.model": "unit-test"}):
                    pass
            spans = [json.loads(line) for line in (Path(temp_dir) / "telemetry.jsonl").read_text().splitlines()]
            self.assertEqual([item["span_name"] for item in spans], ["llm.generate", "task_execution"])
            self.assertEqual(spans[0]["attributes"]["llm.model"], "unit-test")

    def test_metrics_compute_latency_and_rates_from_records(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            (run_dir / "attempts.jsonl").write_text(json.dumps({"ttft_ms": 10, "api_cost_usd": 0, "mode": "independent", "split": "development"}) + "\n")
            (run_dir / "results.jsonl").write_text(json.dumps({"attempts_completed": 1, "solve@1": True, "first_hidden_pass_attempt": 1, "mode": "independent", "split": "development"}) + "\n")
            spans = [
                {"trace_id": "trace-1", "span_name": "task_execution", "duration_ms": 20, "status": "ok", "attributes": {"experiment.mode": "independent", "task.split": "development", "task.step_count": 1}},
                {"trace_id": "trace-1", "span_name": "llm.generate", "duration_ms": 12, "status": "ok", "attributes": {"experiment.mode": "independent", "llm.ttft_ms": 10, "llm.cost_usd": 0}},
                {"trace_id": "trace-1", "span_name": "evaluator.public", "duration_ms": 2, "status": "ok", "attributes": {"experiment.mode": "independent", "tool.split": "public"}},
            ]
            (run_dir / "telemetry.jsonl").write_text("\n".join(json.dumps(item) for item in spans) + "\n")
            metrics = build_metrics(run_dir)
            self.assertEqual(metrics["overall"]["latency_ms"]["ttft_p50"], 10)
            self.assertEqual(metrics["overall"]["latency_ms"]["e2e_p50"], 20)
            self.assertEqual(metrics["overall"]["rates"]["failure_rate"], 0)
            self.assertIsNone(metrics["overall"]["rates"]["escalation_rate"])
            split_metrics = metrics["by_split"]["development"]
            self.assertEqual(split_metrics["latency_ms"]["ttft_p50"], 10)
            self.assertEqual(split_metrics["counts"]["evaluator_calls"], 1)
            mode_split_metrics = metrics["by_mode_and_split"]["independent/development"]
            self.assertEqual(mode_split_metrics["counts"]["evaluator_calls"], 1)

    def test_repeat_seed_is_paired_across_modes(self):
        self.assertEqual(attempt_seed(10, 4, 2, 3), 10 + 4 * 1000 + 2 * 1_000_000 + 2)


class HiddenTelemetryPrivacyTests(unittest.TestCase):
    def test_hidden_evaluator_span_does_not_enumerate_hidden_test_ids(self):
        class FakeSpan:
            def __init__(self):
                self.attributes = {}
            def __enter__(self):
                return self
            def __exit__(self, *_args):
                return False
            def set_attribute(self, key, value):
                self.attributes[key] = value

        class FakeTelemetry:
            def __init__(self):
                self.last_span = None
            def span(self, _name, _attributes):
                self.last_span = FakeSpan()
                return self.last_span

        class FakeSandbox:
            def evaluate(self, _code, _function_name, cases):
                return {
                    "passed": True,
                    "passed_count": len(cases),
                    "total_count": len(cases),
                    "cases": [
                        {"case_id": case["case_id"], "passed": True, "peak_rss_kb": 100}
                        for case in cases
                    ],
                }

        telemetry = FakeTelemetry()
        cases = [
            {"case_id": "hidden_01", "args": [1], "expected": 1},
            {"case_id": "hidden_02", "args": [2], "expected": 2},
        ]
        _evaluate_traced(telemetry, FakeSandbox(), "def solve(x): return x", "solve", cases, "hidden")
        self.assertNotIn("tool.test_ids", telemetry.last_span.attributes)
        self.assertEqual(telemetry.last_span.attributes["tool.tests_total"], 2)



class RunnerOrchestrationTests(unittest.TestCase):
    def test_runs_both_modes_across_repeats_and_writes_trace_journal(self):
        class FakeOllamaClient:
            def __init__(self, *_args, **_kwargs):
                pass

            def version(self):
                return {"version": "test-ollama"}

            def model_digest(self, _model):
                return "test-digest"

            def chat(self, *_args, **_kwargs):
                return {
                    "content": "def sum_even(nums): return 0\n",
                    "ttft_ms": 1.0,
                    "latency_ms": 2.0,
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_duration_ns": 2_000_000,
                }

        class FakeSandbox:
            def __init__(self, *_args, **_kwargs):
                pass

            def check_available(self):
                return None

            def evaluate(self, _code, _function_name, cases):
                evaluated = [
                    {"case_id": case["case_id"], "passed": True, "status": "passed", "peak_rss_kb": 100}
                    for case in cases
                ]
                return {
                    "ok": True,
                    "passed": True,
                    "passed_count": len(cases),
                    "total_count": len(cases),
                    "cases": evaluated,
                    "container_elapsed_ms": 1.0,
                }

        config = {
            "model": "qwen3.5:9b",
            "ollama_base_url": "http://127.0.0.1:11434",
            "model_request_timeout_seconds": 10,
            "model_retries": 1,
            "keep_alive": "10m",
            "think": False,
            "temperature": 0.2,
            "top_p": 0.95,
            "top_k": 20,
            "num_predict": 128,
            "num_ctx": 1024,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.0,
            "max_code_chars": 30000,
            "base_seed": 123,
            "attempts": 2,
            "checkpoints": [1, 2],
            "sandbox_image": "test-image",
            "phoenix": {"enabled": False},
            "stop_after_public_pass": False,
            "prompt_version": "test-v1",
            "dataset_version": "test-data",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            (project_root / "data/development").mkdir(parents=True)
            import shutil
            shutil.copy(
                ROOT / "data/development/eval_set_dev30_audited.jsonl",
                project_root / "data/development/eval_set_dev30_audited.jsonl",
            )
            from unittest.mock import patch
            with patch("harness.runner.OllamaClient", FakeOllamaClient), patch("harness.runner.DockerSandbox", FakeSandbox):
                run_dir = run_experiment(
                    project_root, copy.deepcopy(config), None, "both", 2,
                    task_limit=1, split="development", repeats=2,
                )
            attempts = [json.loads(line) for line in (run_dir / "attempts.jsonl").read_text().splitlines()]
            results = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]
            telemetry = [json.loads(line) for line in (run_dir / "telemetry.jsonl").read_text().splitlines()]
            self.assertEqual(len(attempts), 8)
            self.assertEqual(len(results), 4)
            self.assertEqual({row["repeat_no"] for row in results}, {1, 2})
            self.assertTrue(all(row["solve@2"] for row in results))
            self.assertIn("task_execution", {row["span_name"] for row in telemetry})
            self.assertIn("llm.generate", {row["span_name"] for row in telemetry})
            self.assertIn("evaluator.hidden", {row["span_name"] for row in telemetry})
            self.assertIn("attempt.evaluation", {row["span_name"] for row in telemetry})
            root_spans = [row for row in telemetry if row["span_name"] == "task_execution"]
            self.assertTrue(all("task.solve_at_1" in row["attributes"] for row in root_spans))
            self.assertTrue(all("task.solve_at_2" in row["attributes"] for row in root_spans))
            self.assertTrue(all("task.solve_at_5" not in row["attributes"] for row in root_spans))
            self.assertTrue(all("task.solve_at_10" not in row["attributes"] for row in root_spans))
            seed_map = {(row["repeat_no"], row["attempt_no"], row["mode"]): row["seed"] for row in attempts}
            for repeat in (1, 2):
                for attempt in (1, 2):
                    self.assertEqual(
                        seed_map[(repeat, attempt, "independent")],
                        seed_map[(repeat, attempt, "feedback")],
                    )
            self.assertTrue((run_dir / "metrics.json").is_file())


class ReplayTests(unittest.TestCase):
    def test_replay_reuses_saved_candidate_and_never_calls_model(self):
        class FakeSandbox:
            def __init__(self, *_args, **_kwargs):
                pass

            def check_available(self):
                return None

            def evaluate(self, _code, _function_name, cases):
                return {
                    "passed": True,
                    "passed_count": len(cases),
                    "total_count": len(cases),
                    "container_elapsed_ms": 1,
                    "cases": [
                        {"case_id": case["case_id"], "passed": True, "status": "passed", "peak_rss_kb": 10}
                        for case in cases
                    ],
                }

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            (project_root / "data/development").mkdir(parents=True)
            import shutil
            shutil.copy(
                ROOT / "data/development/eval_set_dev30_audited.jsonl",
                project_root / "data/development/eval_set_dev30_audited.jsonl",
            )
            run_dir = project_root / "runs/test-run"
            run_dir.mkdir(parents=True)
            config = {
                "max_code_chars": 30000,
                "sandbox_image": "test-image",
                "phoenix": {"enabled": False},
            }
            (run_dir / "run.json").write_text(json.dumps({
                "run_id": "test-run",
                "split": "development",
                "dataset_paths": ["data/development/eval_set_dev30_audited.jsonl"],
                "config": config,
            }))
            attempt = {
                "run_id": "test-run",
                "task_id": "T01",
                "split": "development",
                "mode": "independent",
                "repeat_no": 1,
                "attempt_no": 1,
                "trace_id": "original-trace-id",
                "llm_span_id": "original-llm-span-id",
                "raw_response": "This raw answer deliberately differs from the saved code.",
                "candidate_code": "def sum_even(nums): return sum(x for x in nums if x % 2 == 0)",
            }
            (run_dir / "attempts.jsonl").write_text(json.dumps(attempt) + "\n")
            from unittest.mock import patch
            with patch("harness.replay.DockerSandbox", FakeSandbox):
                result = replay_attempt(project_root, "test-run", "T01", "independent", 1, 1)
            self.assertFalse(result["llm_call_made"])
            self.assertEqual(result["source_trace_id"], "original-trace-id")
            self.assertTrue(result["hidden_pass"])
            self.assertFalse(result["candidate_reconstructed_from_raw_response"])
            self.assertTrue(result["candidate_matches_saved_code"])
            self.assertEqual(len((run_dir / "replays.jsonl").read_text().splitlines()), 1)
            replay_spans = [json.loads(line) for line in (run_dir / "telemetry.jsonl").read_text().splitlines()]
            self.assertIn("replay_execution", [row["span_name"] for row in replay_spans])


class SandboxEvaluatorTests(unittest.TestCase):
    def test_evaluator_runs_candidate_and_compares_cases(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            candidate = temp / "candidate.py"
            candidate.write_text("def solve(x):\n    return x * 2\n", encoding="utf-8")
            env = dict(os.environ)
            env["HARNESS_WORKER_PATH"] = str(ROOT / "sandbox" / "worker.py")
            command = [
                sys.executable, str(ROOT / "sandbox" / "evaluate.py"),
                "--candidate", str(candidate), "--function", "solve",
                "--per-test-timeout", "2", "--output-limit", "32768",
            ]
            cases = [
                {"case_id": "public_01", "args": [3], "expected": 6},
                {"case_id": "public_02", "args": [-2], "expected": -4},
                {"case_id": "public_03", "args": [4], "expected": 9},
            ]
            result = subprocess.run(
                command, input=json.dumps(cases), capture_output=True, text=True, env=env, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["total_count"], 3)
            self.assertEqual(payload["cases"][0]["status"], "ok")
            self.assertEqual(payload["cases"][0]["actual"], 6)
            self.assertEqual(payload["cases"][2]["actual"], 8)
            self.assertNotIn("expected", payload["cases"][0])

    def test_evaluator_enforces_wall_timeout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            candidate = temp / "candidate.py"
            candidate.write_text("import time\ndef solve(x):\n    time.sleep(5)\n    return x\n", encoding="utf-8")
            env = dict(os.environ)
            env["HARNESS_WORKER_PATH"] = str(ROOT / "sandbox" / "worker.py")
            command = [
                sys.executable, str(ROOT / "sandbox" / "evaluate.py"),
                "--candidate", str(candidate), "--function", "solve",
                "--per-test-timeout", "0.5", "--output-limit", "32768",
            ]
            result = subprocess.run(
                command,
                input=json.dumps([{"case_id": "public_01", "args": [1], "expected": 1}]),
                capture_output=True, text=True, env=env, timeout=15,
            )
            payload = json.loads(result.stdout)
            self.assertEqual(payload["cases"][0]["status"], "timeout")

    def test_candidate_output_is_capped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            candidate = temp / "candidate.py"
            candidate.write_text("import os\ndef solve(x):\n    os.write(1, b'x' * 100000)\n    return x\n", encoding="utf-8")
            env = dict(os.environ)
            env["HARNESS_WORKER_PATH"] = str(ROOT / "sandbox" / "worker.py")
            command = [
                sys.executable, str(ROOT / "sandbox" / "evaluate.py"),
                "--candidate", str(candidate), "--function", "solve",
                "--per-test-timeout", "2", "--output-limit", "1024",
            ]
            result = subprocess.run(
                command,
                input=json.dumps([{"case_id": "public_01", "args": [1], "expected": 1}]),
                capture_output=True, text=True, env=env, timeout=15,
            )
            payload = json.loads(result.stdout)
            self.assertEqual(payload["cases"][0]["status"], "output_limit")


class DockerHostBoundaryTests(unittest.TestCase):
    def test_expected_values_are_not_sent_to_docker_container(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            bin_dir = temp / "bin"
            bin_dir.mkdir()
            docker_script = bin_dir / "docker"
            docker_script.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "payload = json.load(sys.stdin)\n"
                "open(os.environ['DOCKER_STDIN_CAPTURE'], 'w').write(json.dumps(payload))\n"
                "open(os.environ['DOCKER_ARGS_CAPTURE'], 'w').write(' '.join(sys.argv[1:]))\n"
                "cases = [{'status':'ok','actual': c['args'][0] * 2,'case_id':c['case_id'],'elapsed_ms':1,'peak_rss_kb':1234} for c in payload]\n"
                "print(json.dumps({'ok': True, 'cases': cases, 'total_count': len(cases), 'elapsed_ms': len(cases)}))\n",
                encoding="utf-8",
            )
            docker_script.chmod(docker_script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            env = dict(os.environ)
            env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
            env["DOCKER_STDIN_CAPTURE"] = str(temp / "stdin.json")
            env["DOCKER_ARGS_CAPTURE"] = str(temp / "args.txt")
            config = {
                "sandbox_image": "qwen-solvability-sandbox:py312",
                "sandbox_memory": "512m",
                "sandbox_cpus": "1.0",
                "sandbox_pids_limit": 64,
                "per_test_timeout_seconds": 3.0,
                "container_timeout_seconds": 15,
                "sandbox_output_limit_bytes": 131072,
            }
            sandbox = DockerSandbox(config, ROOT)
            original_path = os.environ.get("PATH", "")
            try:
                os.environ["PATH"] = env["PATH"]
                os.environ["DOCKER_STDIN_CAPTURE"] = env["DOCKER_STDIN_CAPTURE"]
                os.environ["DOCKER_ARGS_CAPTURE"] = env["DOCKER_ARGS_CAPTURE"]
                result = sandbox.evaluate(
                    "def solve(x): return x * 2\n", "solve",
                    [{"case_id": "hidden_01", "args": [3], "expected": 6}],
                )
            finally:
                os.environ["PATH"] = original_path
                os.environ.pop("DOCKER_STDIN_CAPTURE", None)
                os.environ.pop("DOCKER_ARGS_CAPTURE", None)
            sent = json.loads((temp / "stdin.json").read_text())
            args = (temp / "args.txt").read_text()
            self.assertEqual(sent, [{"case_id": "hidden_01", "args": [3]}])
            self.assertNotIn("expected", json.dumps(sent))
            self.assertIn("--network none", args)
            self.assertIn("--read-only", args)
            self.assertIn("--cap-drop ALL", args)
            self.assertTrue(result["passed"])
            self.assertEqual(result["passed_count"], 1)
            self.assertEqual(result["cases"][0]["peak_rss_kb"], 1234)


class EqualityTests(unittest.TestCase):
    def test_json_type_aware_comparison(self):
        self.assertTrue(same_value([1, True], [1, True]))
        self.assertFalse(same_value(True, 1))
        self.assertFalse(same_value([1], [True]))
        self.assertTrue(same_value({"a": [1]}, {"a": [1]}))


if __name__ == "__main__":
    unittest.main()
