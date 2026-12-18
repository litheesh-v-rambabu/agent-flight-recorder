"""Thread-safe SQLite store for runs, spans, detections, labels and regression artefacts."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Iterator

_JSON_COLUMNS = {"input", "output", "attributes", "metadata", "rule_hits", "assertions", "payload"}


def _dumps(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in row.keys():
        value = row[key]
        if key in _JSON_COLUMNS and isinstance(value, str):
            try:
                value = json.loads(value)
            except (json.JSONDecodeError, TypeError):
                pass
        out[key] = value
    return out


class Store:
    """A small repository over SQLite. One connection per thread, WAL mode for concurrent readers."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._lock = threading.RLock()
        self._shared: sqlite3.Connection | None = None
        if self.path == ":memory:":
            # In-memory DBs are per-connection, so share one connection across threads.
            self._shared = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared.row_factory = sqlite3.Row
        self.migrate()

    # -- connection handling -------------------------------------------------
    @property
    def conn(self) -> sqlite3.Connection:
        if self._shared is not None:
            return self._shared
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            self._local.conn = conn
        return conn

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self.conn
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def migrate(self) -> None:
        sql = resources.files("afr.storage").joinpath("schema.sql").read_text()
        with self._lock:
            self.conn.executescript(sql)
            self.conn.commit()

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [_row_to_dict(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def scalar(self, sql: str, params: Iterable[Any] = ()) -> Any:
        with self._lock:
            row = self.conn.execute(sql, tuple(params)).fetchone()
        return None if row is None else row[0]

    # -- runs ---------------------------------------------------------------
    def upsert_run(self, run: dict[str, Any]) -> None:
        cols = [
            "run_id", "task_id", "task_input", "agent_name", "agent_version", "started_at", "ended_at",
            "status", "final_output", "expected_output", "total_tokens", "total_cost_usd", "n_spans", "metadata",
        ]
        values = [_dumps(run.get(c)) if c in _JSON_COLUMNS else run.get(c) for c in cols]
        for col, default in (("agent_name", "agent"), ("status", "running"), ("metadata", "{}"),
                             ("total_tokens", 0), ("total_cost_usd", 0.0), ("n_spans", 0)):
            if values[cols.index(col)] is None:
                values[cols.index(col)] = default
        explicit = {c for c in cols if run.get(c) is not None}
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols[1:] if c in explicit) or "run_id=run_id"
        with self.tx() as conn:
            conn.execute(
                f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
                f"ON CONFLICT(run_id) DO UPDATE SET {updates}",
                values,
            )

    def finish_run(self, run_id: str) -> None:
        """Roll span totals up onto the run row."""
        with self.tx() as conn:
            conn.execute(
                """UPDATE runs SET
                       n_spans = (SELECT COUNT(*) FROM spans WHERE run_id = ?),
                       total_tokens = (SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) FROM spans WHERE run_id = ?),
                       total_cost_usd = (SELECT COALESCE(SUM(cost_usd), 0) FROM spans WHERE run_id = ?)
                   WHERE run_id = ?""",
                (run_id, run_id, run_id, run_id),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        return rows[0] if rows else None

    def list_runs(self, limit: int = 100, offset: int = 0, version: str | None = None,
                  status: str | None = None) -> list[dict[str, Any]]:
        sql = ("SELECT r.*, d.is_failure AS detected_failure, d.score AS failure_score, d.cluster_label "
               "FROM runs r LEFT JOIN detections d ON d.run_id = r.run_id WHERE 1=1")
        params: list[Any] = []
        if version:
            sql += " AND r.agent_version = ?"
            params.append(version)
        if status:
            sql += " AND r.status = ?"
            params.append(status)
        sql += " ORDER BY r.started_at DESC LIMIT ? OFFSET ?"
        params += [limit, offset]
        return self.query(sql, params)

    # -- spans --------------------------------------------------------------
    def insert_spans(self, spans: list[dict[str, Any]]) -> None:
        if not spans:
            return
        cols = [
            "span_id", "run_id", "parent_id", "kind", "name", "started_at", "ended_at", "status", "input",
            "output", "error", "model", "prompt_tokens", "completion_tokens", "cost_usd", "attributes",
        ]
        rows = [[_dumps(s.get(c)) if c in _JSON_COLUMNS else s.get(c) for c in cols] for s in spans]
        with self.tx() as conn:
            conn.executemany(
                f"INSERT OR REPLACE INTO spans ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", rows
            )

    def get_spans(self, run_id: str) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM spans WHERE run_id = ? ORDER BY started_at, rowid", (run_id,))

    # -- detections & labels -------------------------------------------------
    def save_detections(self, rows: list[dict[str, Any]]) -> None:
        cols = ["run_id", "is_failure", "score", "rule_hits", "judge_score", "judge_reason",
                "cluster_id", "cluster_label", "x", "y", "analyzed_at"]
        data = [[_dumps(r.get(c)) if c in _JSON_COLUMNS else r.get(c) for c in cols] for r in rows]
        with self.tx() as conn:
            conn.executemany(
                f"INSERT OR REPLACE INTO detections ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", data
            )

    def save_labels(self, rows: list[dict[str, Any]]) -> None:
        with self.tx() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO labels (run_id, is_failure, category, labeler, note) VALUES (?,?,?,?,?)",
                [(r["run_id"], int(r["is_failure"]), r.get("category"), r.get("labeler", "human"), r.get("note"))
                 for r in rows],
            )

    # -- regression ---------------------------------------------------------
    def save_test_cases(self, rows: list[dict[str, Any]]) -> None:
        with self.tx() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO test_cases (case_id, source_run, task_id, task_input, assertions, category, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                [(r["case_id"], r.get("source_run"), r["task_id"], r.get("task_input"), _dumps(r["assertions"]),
                  r.get("category"), r["created_at"]) for r in rows],
            )

    def save_report(self, report_id: str, baseline: str, candidate: str, created_at: float, verdict: str,
                    payload: dict[str, Any]) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO regression_reports VALUES (?,?,?,?,?,?)",
                (report_id, baseline, candidate, created_at, verdict, _dumps(payload)),
            )

    def save_analysis(self, analysis_id: str, created_at: float, payload: dict[str, Any]) -> None:
        with self.tx() as conn:
            conn.execute("INSERT OR REPLACE INTO analyses VALUES (?,?,?)", (analysis_id, created_at, _dumps(payload)))

    def latest_analysis(self) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM analyses ORDER BY created_at DESC LIMIT 1")
        return rows[0]["payload"] if rows else None

    def latest_report(self) -> dict[str, Any] | None:
        rows = self.query("SELECT payload FROM regression_reports ORDER BY created_at DESC LIMIT 1")
        return rows[0]["payload"] if rows else None

    def versions(self) -> list[str]:
        return [r["agent_version"] for r in self.query(
            "SELECT agent_version, MIN(started_at) t FROM runs GROUP BY agent_version ORDER BY t")]

    def reset(self) -> None:
        with self.tx() as conn:
            for table in ("analyses", "regression_reports", "test_cases", "labels", "detections", "spans", "runs"):
                conn.execute(f"DELETE FROM {table}")
