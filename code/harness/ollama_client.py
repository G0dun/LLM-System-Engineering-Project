from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, timeout_seconds: int = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read(2000).decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaError(f"Не удалось обратиться к Ollama ({self.base_url}): {exc}") from exc
        try:
            result = json.loads(data.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise OllamaError("Ollama вернула некорректный JSON.") from exc
        if not isinstance(result, dict):
            raise OllamaError("Ollama вернула неожиданный формат ответа.")
        return result

    def tags(self) -> dict[str, Any]:
        return self._request("GET", "/api/tags")

    def version(self) -> dict[str, Any]:
        return self._request("GET", "/api/version")

    def model_digest(self, model: str) -> str | None:
        tags = self.tags().get("models", [])
        for item in tags:
            if item.get("name") == model or item.get("model") == model:
                return item.get("digest")
        return None

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any],
        think: bool,
        keep_alive: str,
    ) -> dict[str, Any]:
        """Stream an Ollama chat response and measure time to first generated text."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": think,
            "keep_alive": keep_alive,
            "options": options,
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/api/chat",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        first_token_at: float | None = None
        content_parts: list[str] = []
        final: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                while True:
                    line = response.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                    except json.JSONDecodeError as exc:
                        raise OllamaError("Ollama вернула некорректный streaming JSON.") from exc
                    if not isinstance(chunk, dict):
                        raise OllamaError("Ollama вернула неожиданный streaming-формат.")
                    if chunk.get("error"):
                        raise OllamaError(f"Ollama stream error: {chunk['error']}")

                    message = chunk.get("message") or {}
                    text = message.get("content") or ""
                    if not isinstance(text, str):
                        raise OllamaError("Ollama вернула ответ без текстового поля message.content.")
                    if text:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        content_parts.append(text)
                    if chunk.get("done"):
                        final = chunk
        except urllib.error.HTTPError as exc:
            detail = exc.read(2000).decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaError(f"Не удалось обратиться к Ollama ({self.base_url}): {exc}") from exc

        finished = time.perf_counter()
        content = "".join(content_parts)
        if not content and not final:
            raise OllamaError("Ollama завершила streaming без ответа.")
        return {
            "content": content,
            "ttft_ms": (first_token_at - started) * 1000 if first_token_at is not None else None,
            "latency_ms": (finished - started) * 1000,
            "prompt_tokens": final.get("prompt_eval_count"),
            "completion_tokens": final.get("eval_count"),
            "total_duration_ns": final.get("total_duration"),
            "load_duration_ns": final.get("load_duration"),
            "prompt_eval_duration_ns": final.get("prompt_eval_duration"),
            "eval_duration_ns": final.get("eval_duration"),
            "done_reason": final.get("done_reason"),
        }
