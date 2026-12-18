"""Where finished runs go: straight into SQLite, over HTTP to the collector, or into memory."""
from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Protocol

log = logging.getLogger("afr.exporters")


class Exporter(Protocol):
    def on_run_start(self, run: dict[str, Any]) -> None: ...
    def on_span_end(self, span: dict[str, Any]) -> None: ...
    def export(self, run: dict[str, Any], spans: list[dict[str, Any]]) -> None: ...


class _Base:
    def on_run_start(self, run: dict[str, Any]) -> None:  # pragma: no cover - optional hook
        pass

    def on_span_end(self, span: dict[str, Any]) -> None:  # pragma: no cover - optional hook
        pass


class MemoryExporter(_Base):
    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self.spans: list[dict[str, Any]] = []

    def export(self, run: dict[str, Any], spans: list[dict[str, Any]]) -> None:
        self.runs.append(run)
        self.spans.extend(spans)


class SQLiteExporter(_Base):
    """Writes the finished run and its spans to the local store in one go."""

    def __init__(self, store_or_path: Any, on_export: Any = None) -> None:
        from afr.storage import Store

        self.store = store_or_path if isinstance(store_or_path, Store) else Store(store_or_path)
        self.on_export = on_export

    def export(self, run: dict[str, Any], spans: list[dict[str, Any]]) -> None:
        self.store.upsert_run(run)
        self.store.insert_spans(spans)
        self.store.finish_run(run["run_id"])
        if self.on_export:
            self.on_export(run)


class HTTPExporter(_Base):
    """Ships runs to the FastAPI collector (POST /v1/runs) from a background thread.

    Never blocks the agent: payloads go into a bounded queue and are dropped (with a warning)
    if the collector is unreachable for long.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 5.0, max_queue: int = 10_000,
                 blocking: bool = False) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout)
        self.blocking = blocking
        self.q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max_queue)
        self.dropped = 0
        self._worker: threading.Thread | None = None
        if not blocking:
            self._worker = threading.Thread(target=self._loop, name="afr-http-exporter", daemon=True)
            self._worker.start()

    def _send(self, payload: dict[str, Any]) -> None:
        for attempt in range(3):
            try:
                r = self.client.post(f"{self.base_url}/v1/runs", json=payload)
                r.raise_for_status()
                return
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    self.dropped += 1
                    log.warning("afr: dropping run %s after 3 attempts: %s", payload["run"].get("run_id"), exc)

    def _loop(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            self._send(item)
            self.q.task_done()

    def export(self, run: dict[str, Any], spans: list[dict[str, Any]]) -> None:
        payload = {"run": run, "spans": spans}
        if self.blocking:
            self._send(payload)
            return
        try:
            self.q.put_nowait(payload)
        except queue.Full:
            self.dropped += 1

    def flush(self, timeout: float = 30.0) -> None:
        if self._worker is None:
            return
        done = threading.Event()

        def waiter() -> None:
            self.q.join()
            done.set()

        threading.Thread(target=waiter, daemon=True).start()
        done.wait(timeout)


class MultiExporter(_Base):
    def __init__(self, *exporters: Any) -> None:
        self.exporters = exporters

    def on_run_start(self, run: dict[str, Any]) -> None:
        for e in self.exporters:
            e.on_run_start(run)

    def on_span_end(self, span: dict[str, Any]) -> None:
        for e in self.exporters:
            e.on_span_end(span)

    def export(self, run: dict[str, Any], spans: list[dict[str, Any]]) -> None:
        for e in self.exporters:
            e.export(run, spans)
