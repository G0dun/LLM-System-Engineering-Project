from __future__ import annotations

import json
import time
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_value(value: Any, limit: int = 12000) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "…[truncated]"


def _otel_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int, float)):
        return value[:12000] if isinstance(value, str) else value
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, (str, bool, int, float)) for item in value):
            return tuple(item[:2000] if isinstance(item, str) else item for item in value[:100])
    return _json_value(value)


def set_attributes(span: Any, attributes: dict[str, Any]) -> None:
    """Set JSON-safe OpenTelemetry attributes, omitting null values."""
    for key, value in attributes.items():
        converted = _otel_value(value)
        if converted is not None:
            span.set_attribute(str(key), converted)


def span_ids(span: Any) -> dict[str, str | None]:
    context = span.get_span_context()
    if not context or not context.is_valid:
        return {"trace_id": None, "span_id": None}
    return {
        "trace_id": f"{context.trace_id:032x}",
        "span_id": f"{context.span_id:016x}",
    }


class _NoopSpan:
    def __init__(self) -> None:
        self.attributes: dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def set_status(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def record_exception(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def get_span_context(self) -> Any:
        return None


class Telemetry:
    """Phoenix tracing plus a local, reconstructable JSONL span journal."""

    def __init__(self, run_dir: Path, config: dict[str, Any]):
        self.run_dir = run_dir
        self.log_path = run_dir / "telemetry.jsonl"
        self.enabled = bool(config.get("phoenix", {}).get("enabled", True))
        self.provider = None
        self.tracer = None
        if self.enabled:
            try:
                from phoenix.otel import register
            except ImportError as exc:
                raise RuntimeError(
                    "Phoenix tracing is enabled, but arize-phoenix-otel is not installed. "
                    "Install it with: python3 -m pip install arize-phoenix-otel"
                ) from exc
            phoenix_config = config.get("phoenix", {})
            self.provider = register(
                project_name=str(phoenix_config.get("project_name", "bot-sdaet-kt4")),
                endpoint=str(phoenix_config.get("endpoint", "http://127.0.0.1:6006/v1/traces")),
                protocol=str(phoenix_config.get("protocol", "http/protobuf")),
                batch=bool(phoenix_config.get("batch", True)),
                verbose=bool(phoenix_config.get("verbose", False)),
            )
            self.tracer = self.provider.get_tracer("llm-solvability-harness")

    @contextmanager
    def span(self, name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
        attributes = attributes or {}
        started_wall = _timestamp()
        started = time.perf_counter()

        if self.enabled and self.tracer is not None:
            from opentelemetry import trace
            from opentelemetry.trace import Status, StatusCode

            parent = trace.get_current_span().get_span_context()
            parent_span_id = f"{parent.span_id:016x}" if parent and parent.is_valid else None
            with self.tracer.start_as_current_span(name) as span:
                set_attributes(span, attributes)
                context = span.get_span_context()
                trace_id = f"{context.trace_id:032x}"
                span_id = f"{context.span_id:016x}"
                error: BaseException | None = None
                try:
                    yield span
                except BaseException as exc:
                    error = exc
                    span.record_exception(exc)
                    span.set_status(Status(StatusCode.ERROR, str(exc)[:1000]))
                    raise
                finally:
                    duration_ms = (time.perf_counter() - started) * 1000
                    current_attributes = dict(getattr(span, "attributes", {}) or {})
                    self._append_span({
                        "timestamp": started_wall,
                        "ended_at": _timestamp(),
                        "trace_id": trace_id,
                        "span_id": span_id,
                        "parent_span_id": parent_span_id,
                        "span_name": name,
                        "duration_ms": round(duration_ms, 3),
                        "status": "error" if error else "ok",
                        "error_type": type(error).__name__ if error else None,
                        "error": str(error)[:2000] if error else None,
                        "attributes": current_attributes,
                    })
        else:
            span = _NoopSpan()
            set_attributes(span, attributes)
            try:
                yield span
            finally:
                self._append_span({
                    "timestamp": started_wall,
                    "ended_at": _timestamp(),
                    "trace_id": None,
                    "span_id": None,
                    "parent_span_id": None,
                    "span_name": name,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    "status": "ok",
                    "error_type": None,
                    "error": None,
                    "attributes": dict(span.attributes),
                })

    def _append_span(self, record: dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            stream.flush()

    def flush(self) -> None:
        if self.provider is not None:
            try:
                self.provider.force_flush()
            except Exception as exc:  # noqa: BLE001 - exporter failure must not discard local telemetry
                warnings.warn(f"Phoenix trace export failed; local telemetry.jsonl is preserved: {exc}")

    def shutdown(self) -> None:
        if self.provider is not None:
            try:
                self.provider.force_flush()
            except Exception as exc:  # noqa: BLE001
                warnings.warn(f"Phoenix trace flush failed; local telemetry.jsonl is preserved: {exc}")
            try:
                self.provider.shutdown()
            except Exception as exc:  # noqa: BLE001
                warnings.warn(f"Phoenix provider shutdown failed; local telemetry.jsonl is preserved: {exc}")
            self.provider = None
            self.tracer = None
