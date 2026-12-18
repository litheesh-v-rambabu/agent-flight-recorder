"""Core recorder.

A *run* is one agent episode (a trace). Inside it, *spans* form a tree: the agent loop, each
LLM call, each tool call. Context propagation uses ``contextvars`` so nested calls, threads
started with ``contextvars.copy_context`` and asyncio tasks all attach to the right parent.

    rec = Recorder(SQLiteExporter("runs.db"))
    with rec.run(task_id="t-42", task_input="Book a flight", agent_version="v1.2") as run:
        with rec.span("plan", kind="llm", model="claude-opus-5-5") as s:
            s.set_output(text)
            s.set_usage(prompt_tokens=812, completion_tokens=96)
        run.set_output("Booked UA 123")
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional
from contextlib import contextmanager

from afr.tracing.exporters import Exporter, MemoryExporter

# Rough public list prices per 1M tokens, used only to give spans a cost estimate.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "mock-llm": (1.0, 4.0),
}

_current_span: contextvars.ContextVar[Optional["Span"]] = contextvars.ContextVar("afr_span", default=None)
_current_run: contextvars.ContextVar[Optional["RunHandle"]] = contextvars.ContextVar("afr_run", default=None)


def _id() -> str:
    return uuid.uuid4().hex[:16]


def _safe(value: Any, limit: int = 8000) -> Any:
    """Make a value JSON-friendly and bounded so giant prompts don't bloat the DB."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"... [truncated {len(value) - limit} chars]"
    if isinstance(value, dict):
        return {str(k): _safe(v, limit) for k, v in list(value.items())[:200]}
    if isinstance(value, (list, tuple)):
        return [_safe(v, limit) for v in list(value)[:200]]
    return _safe(repr(value), limit)


@dataclass
class Span:
    run_id: str
    name: str
    kind: str = "step"
    parent_id: Optional[str] = None
    span_id: str = field(default_factory=_id)
    started_at: float = 0.0
    ended_at: Optional[float] = None
    status: str = "ok"
    input: Any = None
    output: Any = None
    error: Optional[str] = None
    model: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)

    def set_input(self, value: Any) -> "Span":
        self.input = _safe(value)
        return self

    def set_output(self, value: Any) -> "Span":
        self.output = _safe(value)
        return self

    def set_attr(self, **attrs: Any) -> "Span":
        self.attributes.update(_safe(attrs))
        return self

    def set_usage(self, prompt_tokens: int = 0, completion_tokens: int = 0, model: str | None = None) -> "Span":
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        if model:
            self.model = model
        price = PRICES_PER_MTOK.get(self.model or "", (0.0, 0.0))
        self.cost_usd = (self.prompt_tokens * price[0] + self.completion_tokens * price[1]) / 1_000_000
        return self

    def fail(self, error: BaseException | str) -> "Span":
        self.status = "error"
        if isinstance(error, BaseException):
            self.error = f"{type(error).__name__}: {error}"
            self.attributes.setdefault("traceback", "".join(traceback.format_exception(error))[-2000:])
        else:
            self.error = str(error)
        return self

    @property
    def duration_ms(self) -> float:
        return ((self.ended_at or self.started_at) - self.started_at) * 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id, "run_id": self.run_id, "parent_id": self.parent_id, "kind": self.kind,
            "name": self.name, "started_at": self.started_at, "ended_at": self.ended_at, "status": self.status,
            "input": self.input, "output": self.output, "error": self.error, "model": self.model,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "cost_usd": round(self.cost_usd, 8), "attributes": self.attributes,
        }


@dataclass
class RunHandle:
    run_id: str
    task_id: str
    agent_version: str
    agent_name: str = "agent"
    task_input: Any = None
    expected_output: Any = None
    started_at: float = 0.0
    ended_at: Optional[float] = None
    status: str = "running"
    final_output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    spans: list[Span] = field(default_factory=list)

    def set_output(self, value: Any) -> None:
        self.final_output = _safe(value)

    def to_dict(self) -> dict[str, Any]:
        tokens = sum(s.prompt_tokens + s.completion_tokens for s in self.spans)
        cost = sum(s.cost_usd for s in self.spans)
        return {
            "run_id": self.run_id, "task_id": self.task_id, "task_input": _safe(self.task_input),
            "agent_name": self.agent_name, "agent_version": self.agent_version, "started_at": self.started_at,
            "ended_at": self.ended_at, "status": self.status, "final_output": self.final_output,
            "expected_output": _safe(self.expected_output), "total_tokens": tokens,
            "total_cost_usd": round(cost, 8), "n_spans": len(self.spans), "metadata": self.metadata,
        }


class Recorder:
    """Creates runs and spans and ships finished runs to an exporter."""

    def __init__(self, exporter: Exporter | None = None, clock: Callable[[], float] = time.time,
                 agent_name: str = "agent") -> None:
        self.exporter = exporter or MemoryExporter()
        self.clock = clock
        self.agent_name = agent_name

    # -- runs -----------------------------------------------------------------
    @contextmanager
    def run(self, task_id: str, agent_version: str, task_input: Any = None, expected_output: Any = None,
            run_id: str | None = None, **metadata: Any) -> Iterator[RunHandle]:
        handle = RunHandle(run_id=run_id or _id(), task_id=task_id, agent_version=agent_version,
                           agent_name=self.agent_name, task_input=task_input, expected_output=expected_output,
                           started_at=self.clock(), metadata=_safe(metadata))
        token = _current_run.set(handle)
        self.exporter.on_run_start(handle.to_dict())
        try:
            yield handle
            handle.status = "error" if any(
                s.status == "error" and s.kind == "agent" for s in handle.spans) else "ok"
        except BaseException as exc:  # noqa: BLE001 - we re-raise after recording
            handle.status = "error"
            handle.metadata["exception"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            handle.ended_at = self.clock()
            _current_run.reset(token)
            self.exporter.export(handle.to_dict(), [s.to_dict() for s in handle.spans])

    # -- spans ----------------------------------------------------------------
    @contextmanager
    def span(self, name: str, kind: str = "step", input: Any = None, model: str | None = None,
             **attributes: Any) -> Iterator[Span]:
        run = _current_run.get()
        if run is None:
            raise RuntimeError("Recorder.span() must be used inside Recorder.run()")
        parent = _current_span.get()
        span = Span(run_id=run.run_id, name=name, kind=kind, parent_id=parent.span_id if parent else None,
                    started_at=self.clock(), model=model, attributes=_safe(attributes))
        if input is not None:
            span.set_input(input)
        run.spans.append(span)
        token = _current_span.set(span)
        try:
            yield span
        except BaseException as exc:  # noqa: BLE001
            span.fail(exc)
            raise
        finally:
            span.ended_at = self.clock()
            _current_span.reset(token)
            self.exporter.on_span_end(span.to_dict())

    def event(self, name: str, kind: str = "event", **attributes: Any) -> Span:
        """Record an instantaneous span (zero duration)."""
        with self.span(name, kind=kind, **attributes) as s:
            pass
        return s


def current_span() -> Span | None:
    return _current_span.get()


def current_run() -> RunHandle | None:
    return _current_run.get()


_default_recorder: Recorder | None = None


def set_default_recorder(recorder: Recorder) -> None:
    global _default_recorder
    _default_recorder = recorder


def trace(kind: str = "step", name: str | None = None, recorder: Recorder | None = None,
          capture_args: bool = True) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that turns a function (sync or async) into a span.

        @trace(kind="tool")
        def search_flights(origin, dest): ...
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        span_name = name or fn.__name__

        def _rec() -> Recorder | None:
            return recorder or _default_recorder

        def _inputs(args: tuple, kwargs: dict) -> Any:
            if not capture_args:
                return None
            try:
                bound = inspect.signature(fn).bind_partial(*args, **kwargs)
                return {k: v for k, v in bound.arguments.items() if k != "self"}
            except TypeError:
                return {"args": args, "kwargs": kwargs}

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                rec = _rec()
                if rec is None or current_run() is None:
                    return await fn(*args, **kwargs)
                with rec.span(span_name, kind=kind, input=_inputs(args, kwargs)) as s:
                    result = await fn(*args, **kwargs)
                    s.set_output(result)
                    return result
            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            rec = _rec()
            if rec is None or current_run() is None:
                return fn(*args, **kwargs)
            with rec.span(span_name, kind=kind, input=_inputs(args, kwargs)) as s:
                result = fn(*args, **kwargs)
                s.set_output(result)
                return result
        return wrapper

    return decorator
