# ◉ Agent Flight Recorder

**Black-box tracing, failure analysis and release gating for LLM agents.**

Agent Flight Recorder records every LLM call and tool call an agent makes as structured spans,
finds the runs that went wrong (rules + LLM-as-judge + embedding clusters), turns those failures
into a regression suite, and blocks a release when a new agent version gets measurably worse.

```bash
pip install -e ".[dev]"      # add ,ml for sentence-transformers + UMAP + HDBSCAN
afr demo                     # about 1 minute, no API keys, then opens http://127.0.0.1:8000
```

`afr demo` records 720 runs of a simulated tool-using agent across 120 tasks and three agent
versions, labels a sample, runs failure detection and clustering, runs the release gate twice,
and then starts the live dashboard while new "production" runs keep streaming in.

---

## What's inside

| Layer | What it does | Where |
|---|---|---|
| **Tracing SDK** | `Recorder.run()` / `Recorder.span()` context managers and a `@trace` decorator (sync + async). Spans carry inputs, outputs, errors, model, tokens and cost. Context propagates through `contextvars`. | `afr/tracing/` |
| **Auto-instrumentation** | `instrument_anthropic(client, recorder)` turns every `messages.create` (and `beta.messages.create`) into an `llm` span. | `afr/tracing/integrations.py` |
| **Exporters** | SQLite (local), HTTP (background queue with retries, to the collector), memory, multi. | `afr/tracing/exporters.py` |
| **Span store** | SQLite in WAL mode: `runs`, `spans`, `detections`, `labels`, `test_cases`, `regression_reports`, `analyses`. | `afr/storage/` |
| **Collector + API** | FastAPI: `POST /v1/runs` ingest, query endpoints, background analysis and gate jobs, Server-Sent Events stream. OpenAPI docs at `/docs`. | `afr/server/app.py` |
| **Live dashboard** | Dependency-free HTML/JS: live run feed, throughput chart, span waterfall with inspector and labelling, clickable failure map, detector ablations, release-gate report. | `afr/server/static/` |
| **Failure detection** | 15 rule signals (tool loops, unknown tools, unhandled errors, truncation, format, skipped steps…), a pluggable judge (offline heuristic or Claude), embeddings (sentence-transformers or a TF-IDF/LSA fallback), UMAP + HDBSCAN clustering with c-TF-IDF cluster names. | `afr/detection/` |
| **Regression testing** | Failed traces become test cases with assertions; cases replay on two versions with paired seeds; Wilson intervals, McNemar's test and a Newcombe CI on the difference decide PASS / WARN / BLOCK. | `afr/regression/` |
| **Synthetic agent** | 120 deterministic tasks in 8 domains, a ReAct-style agent with 8 failure modes and 9 harmless quirks (recovered errors, polling, hedging…) so detection is not trivially easy. | `afr/agents/` |

## Architecture

```mermaid
flowchart LR
  subgraph Agents
    A1["Your agent<br/>@trace / Recorder"]
    A2["Claude agent<br/>instrument_anthropic"]
    A3["Simulated agent<br/>120 tasks · 3 versions"]
  end
  A1 & A2 & A3 -->|spans| EX["Exporters<br/>SQLite · HTTP · memory"]
  EX -->|POST /v1/runs| API["FastAPI collector"]
  EX --> DB[("SQLite span store<br/>runs · spans · detections<br/>labels · test cases · reports")]
  API --> DB
  API -->|SSE /api/stream| UI["Live dashboard"]
  DB --> DET["Failure detection"]
  subgraph DET["Failure detection"]
    R["Rule checks"] --> F["Risk score<br/>noisy-OR + judge + cluster prior"]
    J["LLM-as-judge<br/>heuristic or Claude"] --> F
    E["Embeddings<br/>sbert or TF-IDF/LSA"] --> U["UMAP"] --> H["HDBSCAN + c-TF-IDF labels"] --> F
  end
  DET --> DB
  DB --> TC["Failed traces → test cases"]
  TC --> RUN["Replay on baseline + candidate<br/>paired seeds"]
  RUN --> G{"Wilson CIs · McNemar<br/>drop > 7 pts?"}
  G -->|yes| B["BLOCK release<br/>exit 1 in CI"]
  G -->|no| P["PASS / WARN"]
```

More detail in [docs/architecture.md](docs/architecture.md).

## Results on the demo data

These numbers are what this prototype computes on its **synthetic** demo dataset
(`afr demo`, heuristic judge, TF-IDF/LSA embeddings, UMAP, scikit-learn HDBSCAN). The 250
"labels" are the simulator's ground truth for a random sample of 100 failed and 150 clean runs,
standing in for hand labels. They show the pipeline working end to end; they are not a benchmark
of real agents.

**Dataset:** 720 runs · 120 tasks · 3 agent versions (v1.0 ×2, v1.1 ×3, v1.2-rc ×1) · 4,940 spans.

**Failure detection** (threshold 0.5, against 250 labelled runs with 100 failures):

| signal | precision | recall | F1 |
|---|---|---|---|
| rules only | 0.94 | 0.67 | 0.78 |
| judge only | 0.97 | 0.33 | 0.49 |
| rules + judge | **0.93** | **0.69** | **0.79** |
| rules + judge + cluster prior | 0.93 | 0.69 | 0.79 |

What it misses: answers that are wrong but well-grounded in tool output (2 of 20 caught), loops
where the agent varies its arguments (10 of 19), and partial answers after an early stop (5 of 8).
On this data the cluster prior does not add recall; the clusters are still useful for triage
(14 clusters, e.g. "unhandled tool error", "tool loop", "truncated output").

**Release gate** (111 regression cases mined from failed traces × 3 seeds, paired):

| baseline → candidate | pass rate | Δ (95% CI) | McNemar regressed / fixed | verdict |
|---|---|---|---|---|
| v1.0 → v1.1 | 67.0% → 85.9% | +18.9 pts (+14.0 … +23.8) | 9 / 72 | ✅ PASS |
| v1.1 → v1.2-rc | 85.9% → 65.2% | −20.7 pts (−26.0 … −15.4) | 82 / 13 | ⛔ BLOCK |

Run `afr demo` yourself; the numbers are deterministic for a given dependency set and may move
slightly if sentence-transformers or the `hdbscan` package is installed.

## Using it

```bash
afr demo                          # everything, then the dashboard
afr serve                         # dashboard + collector on :8000
afr simulate --live --rate 2      # stream synthetic traffic into a running server
afr simulate --versions v1.0:2,v1.1:3,v1.2-rc:1 --reset   # write straight to SQLite
afr label --from-ground-truth     # or: afr label (interactive) / afr label --csv labels.csv
afr analyze                       # rules → judge → embeddings → UMAP → HDBSCAN
afr eval                          # precision / recall against labels
afr build-tests                   # failed traces → regression cases
afr gate --baseline v1.1 --candidate v1.2-rc --markdown gate.md   # exit 1 on BLOCK
afr export-tests                  # write the suite as a standalone pytest file
afr runs / afr show <run_id>      # terminal span tree
```

### Record your own agent

```python
from afr.storage import Store
from afr.tracing import Recorder, SQLiteExporter, set_default_recorder, trace

recorder = Recorder(SQLiteExporter(Store("data/flight_recorder.db")))
set_default_recorder(recorder)

@trace(kind="tool")
def search(query: str) -> list[str]: ...

with recorder.run(task_id="ticket-42", agent_version="v2.0", task_input="...") as run:
    run.set_output(answer)
```

Use `HTTPExporter("http://127.0.0.1:8000")` instead to stream runs into a running dashboard.

### Record a real Claude agent

[`examples/anthropic_agent.py`](examples/anthropic_agent.py) is a small tool-using agent on
`claude-opus-5-5` (adaptive thinking, server-side refusal fallbacks), instrumented end to end.

```bash
pip install -e ".[llm]"
ant auth login   # or set ANTHROPIC_API_KEY
afr serve &
python examples/anthropic_agent.py "Is it warmer in Lisbon or Oslo, and by how much?"
```

If you run this from Claude Code and it warns that its own `/login` is expiring or has ended,
run `/login` first, otherwise Claude Code can switch to the `ant auth login` credential and bill
that Console organization.

### Use Claude as the judge

```bash
export AFR_JUDGE=anthropic        # default "auto" uses Claude only when credentials exist
afr analyze
```

The judge asks `claude-opus-5-5` for a structured verdict (score, failure type, reason) with
JSON-schema output, and falls back to the offline heuristic judge on any error or refusal.

### Gate releases in CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the tests, then a `release-gate` job
that mines failures, replays the suite on `BASELINE` and `CANDIDATE`, posts the markdown report to
the job summary and fails the job on BLOCK. Set `CANDIDATE: v1.2-rc` to watch it block.

### Docker

```bash
docker compose up --build          # demo on http://localhost:8000
```

## How the statistics work

- **Wilson score interval** for each version's pass rate, which behaves well near 0% and 100%
  and for small suites, unlike the normal approximation.
- **McNemar's test** on paired outcomes: each case runs on both versions with the same seed, so
  only the discordant pairs (regressed vs fixed) carry signal. Exact binomial below 25 discordant
  pairs, chi-square with continuity correction above.
- **Newcombe's interval** (method 10) for the paired difference in pass rates.
- **Gate policy:** BLOCK if the pass rate drops by more than 7 points; WARN if it drops by less
  but McNemar is significant at α = 0.05; otherwise PASS. Both thresholds are configurable
  (`AFR_GATE_MAX_DROP`, `AFR_GATE_ALPHA`).

## Configuration

| variable | default | meaning |
|---|---|---|
| `AFR_DB` | `data/flight_recorder.db` | SQLite path |
| `AFR_SERVER` | `http://127.0.0.1:8000` | collector URL for `HTTPExporter` / `--live` |
| `AFR_JUDGE` | `auto` | `auto`, `heuristic` or `anthropic` |
| `AFR_JUDGE_MODEL` | `claude-opus-5-5` | model for the Claude judge |
| `AFR_EMBEDDER` | `auto` | `auto`, `sbert` or `tfidf` |
| `AFR_SBERT_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model |
| `AFR_GATE_MAX_DROP` | `0.07` | largest allowed pass-rate drop |
| `AFR_GATE_ALPHA` | `0.05` | McNemar significance level for WARN |

## Development

```bash
make test        # 36 tests: storage, tracing, API, rules, judge, pipeline, stats, regression, CLI
```

Statistical functions are pinned to published worked examples (Wilson 81/263, McNemar exact,
Newcombe's paired example).

## License

MIT
