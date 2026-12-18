-- Agent Flight Recorder schema. Every LLM / tool call is a span inside a run (trace).
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    task_id         TEXT NOT NULL,
    task_input      TEXT,
    agent_name      TEXT NOT NULL DEFAULT 'agent',
    agent_version   TEXT NOT NULL,
    started_at      REAL NOT NULL,
    ended_at        REAL,
    status          TEXT NOT NULL DEFAULT 'running',   -- running | ok | error
    final_output    TEXT,
    expected_output TEXT,
    total_tokens    INTEGER DEFAULT 0,
    total_cost_usd  REAL DEFAULT 0,
    n_spans         INTEGER DEFAULT 0,
    metadata        TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS spans (
    span_id      TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    parent_id    TEXT,
    kind         TEXT NOT NULL,          -- agent | llm | tool | retrieval | step
    name         TEXT NOT NULL,
    started_at   REAL NOT NULL,
    ended_at     REAL,
    status       TEXT NOT NULL DEFAULT 'ok',
    input        TEXT,
    output       TEXT,
    error        TEXT,
    model        TEXT,
    prompt_tokens     INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    cost_usd     REAL DEFAULT 0,
    attributes   TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_spans_run ON spans(run_id, started_at);
CREATE INDEX IF NOT EXISTS idx_runs_version ON runs(agent_version, started_at);
CREATE INDEX IF NOT EXISTS idx_runs_task ON runs(task_id);

-- Output of the failure-detection pipeline, one row per run per analysis.
CREATE TABLE IF NOT EXISTS detections (
    run_id          TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    is_failure      INTEGER NOT NULL,
    score           REAL NOT NULL,
    rule_hits       TEXT DEFAULT '[]',
    judge_score     REAL,
    judge_reason    TEXT,
    cluster_id      INTEGER,
    cluster_label   TEXT,
    x               REAL,
    y               REAL,
    analyzed_at     REAL NOT NULL
);

-- Hand labels (ground truth) used to measure detector precision / recall.
CREATE TABLE IF NOT EXISTS labels (
    run_id      TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    is_failure  INTEGER NOT NULL,
    category    TEXT,
    labeler     TEXT DEFAULT 'human',
    note        TEXT
);

-- Regression test cases distilled from failed traces.
CREATE TABLE IF NOT EXISTS test_cases (
    case_id      TEXT PRIMARY KEY,
    source_run   TEXT,
    task_id      TEXT NOT NULL,
    task_input   TEXT,
    assertions   TEXT NOT NULL,
    category     TEXT,
    created_at   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS regression_reports (
    report_id    TEXT PRIMARY KEY,
    baseline     TEXT NOT NULL,
    candidate    TEXT NOT NULL,
    created_at   REAL NOT NULL,
    verdict      TEXT NOT NULL,
    payload      TEXT NOT NULL
);

-- Summary of each detection pass (clusters, evaluation, configuration).
CREATE TABLE IF NOT EXISTS analyses (
    analysis_id  TEXT PRIMARY KEY,
    created_at   REAL NOT NULL,
    payload      TEXT NOT NULL
);
