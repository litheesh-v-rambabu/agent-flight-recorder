"""FastAPI service layer: span ingestion, query API, live event stream and the dashboard."""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from afr import __version__
from afr.config import get_settings
from afr.server.events import EventBus
from afr.storage import Store
from afr import service


class SpanIn(BaseModel):
    span_id: str
    run_id: str
    parent_id: Optional[str] = None
    kind: str = "step"
    name: str
    started_at: float
    ended_at: Optional[float] = None
    status: str = "ok"
    input: Any = None
    output: Any = None
    error: Optional[str] = None
    model: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    attributes: dict[str, Any] = Field(default_factory=dict)


class RunIn(BaseModel):
    run_id: str
    task_id: str
    agent_version: str
    agent_name: str = "agent"
    task_input: Any = None
    expected_output: Any = None
    started_at: float
    ended_at: Optional[float] = None
    status: str = "ok"
    final_output: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LabelIn(BaseModel):
    is_failure: bool
    category: Optional[str] = None
    note: Optional[str] = None


class GateIn(BaseModel):
    baseline: str
    candidate: str
    trials: int = Field(3, ge=1, le=10)


class RunPayload(BaseModel):
    run: RunIn
    spans: list[SpanIn] = Field(default_factory=list)


def _summary(run: dict[str, Any]) -> dict[str, Any]:
    keys = ("run_id", "task_id", "agent_version", "status", "started_at", "ended_at", "total_tokens",
            "total_cost_usd", "n_spans", "final_output", "detected_failure", "failure_score", "cluster_label")
    out = {k: run.get(k) for k in keys}
    if run.get("ended_at") and run.get("started_at"):
        out["duration_s"] = round(run["ended_at"] - run["started_at"], 3)
    return out


def create_app(store: Store | None = None) -> FastAPI:
    settings = get_settings()
    store = store or Store(settings.db_path)
    bus = EventBus()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        bus.bind(asyncio.get_running_loop())
        yield

    app = FastAPI(title="Agent Flight Recorder", version=__version__, lifespan=lifespan,
                  description="Observability, failure analysis and regression gating for LLM agents.")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.store = store
    app.state.bus = bus

    # -- ingestion --------------------------------------------------------------------
    @app.post("/v1/runs", status_code=201, tags=["ingest"])
    def ingest_run(payload: RunPayload) -> dict[str, Any]:
        run = payload.run.model_dump()
        store.upsert_run(run)
        store.insert_spans([s.model_dump() for s in payload.spans])
        store.finish_run(run["run_id"])
        saved = store.get_run(run["run_id"]) or run
        bus.publish("run", _summary(saved))
        return {"run_id": run["run_id"], "n_spans": len(payload.spans)}

    @app.post("/v1/spans", status_code=201, tags=["ingest"])
    def ingest_spans(spans: list[SpanIn]) -> dict[str, Any]:
        rows = [s.model_dump() for s in spans]
        store.insert_spans(rows)
        for rid in {s["run_id"] for s in rows}:
            store.finish_run(rid)
        return {"n_spans": len(rows)}

    # -- query ------------------------------------------------------------------------
    @app.get("/api/health", tags=["meta"])
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "runs": store.scalar("SELECT COUNT(*) FROM runs"),
                "subscribers": bus.n_subscribers}

    @app.get("/api/runs", tags=["query"])
    def list_runs(limit: int = Query(100, le=2000), offset: int = 0, version: Optional[str] = None,
                  status: Optional[str] = None) -> list[dict[str, Any]]:
        return [_summary(r) for r in store.list_runs(limit, offset, version, status)]

    @app.get("/api/runs/{run_id}", tags=["query"])
    def get_run(run_id: str) -> dict[str, Any]:
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(404, "run not found")
        det = store.query("SELECT * FROM detections WHERE run_id = ?", (run_id,))
        label = store.query("SELECT * FROM labels WHERE run_id = ?", (run_id,))
        return {"run": run, "spans": store.get_spans(run_id), "detection": det[0] if det else None,
                "label": label[0] if label else None}

    @app.get("/api/stats", tags=["query"])
    def stats() -> dict[str, Any]:
        totals = store.query(
            """SELECT COUNT(*) runs, COUNT(DISTINCT task_id) tasks, COALESCE(SUM(total_tokens),0) tokens,
                      COALESCE(SUM(total_cost_usd),0) cost, AVG(ended_at - started_at) avg_duration,
                      SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) errored
               FROM runs""")[0]
        totals["spans"] = store.scalar("SELECT COUNT(*) FROM spans")
        totals["detected_failures"] = store.scalar("SELECT COUNT(*) FROM detections WHERE is_failure = 1") or 0
        totals["analyzed"] = store.scalar("SELECT COUNT(*) FROM detections") or 0
        by_version = store.query(
            """SELECT r.agent_version version, COUNT(*) runs,
                      AVG(r.ended_at - r.started_at) avg_duration, AVG(r.total_tokens) avg_tokens,
                      SUM(CASE WHEN d.is_failure=1 THEN 1 ELSE 0 END) detected_failures,
                      SUM(CASE WHEN r.status='error' THEN 1 ELSE 0 END) errored,
                      MIN(r.started_at) first_seen
               FROM runs r LEFT JOIN detections d ON d.run_id = r.run_id
               GROUP BY r.agent_version ORDER BY first_seen""")
        tools = store.query(
            """SELECT name, COUNT(*) calls, SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) errors,
                      AVG((ended_at - started_at) * 1000) avg_ms
               FROM spans WHERE kind = 'tool' GROUP BY name ORDER BY calls DESC LIMIT 20""")
        return {"totals": totals, "by_version": by_version, "tools": tools}

    @app.get("/api/timeseries", tags=["query"])
    def timeseries(buckets: int = Query(48, le=500)) -> list[dict[str, Any]]:
        bounds = store.query("SELECT MIN(started_at) lo, MAX(started_at) hi FROM runs")[0]
        if not bounds["lo"]:
            return []
        lo, hi = bounds["lo"], bounds["hi"] + 1e-6
        width = (hi - lo) / buckets
        rows = store.query(
            f"""SELECT CAST((r.started_at - ?) / ? AS INTEGER) b, COUNT(*) runs,
                       SUM(CASE WHEN d.is_failure=1 THEN 1 ELSE 0 END) failures,
                       SUM(CASE WHEN r.status='error' THEN 1 ELSE 0 END) errored,
                       AVG(r.ended_at - r.started_at) avg_duration, SUM(r.total_tokens) tokens
                FROM runs r LEFT JOIN detections d ON d.run_id = r.run_id GROUP BY b ORDER BY b""",
            (lo, width))
        for row in rows:
            row["t"] = lo + row["b"] * width
        return rows

    # -- analysis & regression ----------------------------------------------------------
    jobs: dict[str, dict[str, Any]] = {}

    def _job(kind: str, fn) -> dict[str, Any]:
        job = {"job_id": kind, "status": "running", "started_at": time.time()}
        jobs[kind] = job

        def work() -> None:
            try:
                job["result"] = fn()
                job["status"] = "done"
            except Exception as exc:  # noqa: BLE001
                job["status"], job["error"] = "error", f"{type(exc).__name__}: {exc}"
            bus.publish(kind, {"status": job["status"], "error": job.get("error")})

        import threading

        threading.Thread(target=work, daemon=True).start()
        return {k: v for k, v in job.items() if k != "result"}

    @app.post("/api/analyze", status_code=202, tags=["analysis"])
    def run_analysis() -> dict[str, Any]:
        if jobs.get("analysis", {}).get("status") == "running":
            return {"job_id": "analysis", "status": "running"}
        return _job("analysis", lambda: service.analyze(store)["meta"])

    @app.get("/api/jobs/{job_id}", tags=["analysis"])
    def job_status(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        return {k: v for k, v in job.items() if k != "result"}

    @app.get("/api/analysis", tags=["analysis"])
    def analysis() -> dict[str, Any]:
        latest = store.latest_analysis()
        if not latest:
            return {"available": False}
        points = store.query(
            """SELECT d.run_id, d.x, d.y, d.cluster_id, d.cluster_label, d.is_failure, d.score,
                      r.agent_version, r.task_id, l.is_failure AS label
               FROM detections d JOIN runs r ON r.run_id = d.run_id LEFT JOIN labels l ON l.run_id = d.run_id""")
        rule_counts = store.query(
            """SELECT json_extract(j.value, '$.rule') rule, COUNT(*) n
               FROM detections d, json_each(d.rule_hits) j GROUP BY rule ORDER BY n DESC""")
        return {"available": True, **latest, "points": points, "rule_counts": rule_counts}

    @app.post("/api/runs/{run_id}/label", tags=["analysis"])
    def label_run(run_id: str, body: LabelIn) -> dict[str, Any]:
        if not store.get_run(run_id):
            raise HTTPException(404, "run not found")
        store.save_labels([{"run_id": run_id, "is_failure": body.is_failure,
                            "category": body.category or ("unknown" if body.is_failure else "ok"),
                            "labeler": "human", "note": body.note}])
        return {"ok": True}

    @app.get("/api/regression/cases", tags=["regression"])
    def regression_cases() -> list[dict[str, Any]]:
        return store.query("SELECT * FROM test_cases ORDER BY category, case_id")

    @app.get("/api/regression/reports", tags=["regression"])
    def regression_reports(limit: int = 20) -> list[dict[str, Any]]:
        rows = store.query("SELECT payload FROM regression_reports ORDER BY created_at DESC LIMIT ?", (limit,))
        return [r["payload"] for r in rows]

    @app.post("/api/regression/gate", status_code=202, tags=["regression"])
    def run_gate(body: GateIn) -> dict[str, Any]:
        if jobs.get("gate", {}).get("status") == "running":
            return {"job_id": "gate", "status": "running"}
        return _job("gate", lambda: service.gate(store, body.baseline, body.candidate, trials=body.trials)["verdict"])

    @app.get("/api/versions", tags=["query"])
    def versions() -> list[str]:
        return store.versions()

    # -- live stream ------------------------------------------------------------------
    @app.get("/api/stream", tags=["live"])
    async def stream(request: Request) -> StreamingResponse:
        q = bus.subscribe()

        async def gen():
            try:
                yield "event: hello\ndata: {}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=15)
                        yield msg
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                bus.unsubscribe(q)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # -- dashboard --------------------------------------------------------------------
    static_dir = Path(str(resources.files("afr.server").joinpath("static")))
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(static_dir / "index.html")

    app.state.started_at = time.time()
    return app
