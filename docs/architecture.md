# Architecture

## Data model

A **run** is one attempt by one agent version at one task. A run owns a tree of **spans**:

| span kind | recorded by | carries |
|---|---|---|
| `agent` | `Recorder.run()` root | task input, final answer |
| `llm` | `@trace(kind="llm")`, `instrument_anthropic` | prompt, response blocks, model, input/output tokens, cost, stop reason |
| `tool` | `@trace(kind="tool")` | arguments, result, error |
| anything else | `Recorder.span(name, kind=...)` | free-form attributes |

Spans are written when they close; the run row rolls up span count, tokens and cost.

## Ingestion path

1. The agent calls traced functions; `contextvars` track the current run and parent span, so
   nesting works across sync and async code without passing handles around.
2. On run completion the exporter ships the run and its spans: `SQLiteExporter` writes directly,
   `HTTPExporter` queues them on a background thread and POSTs to `/v1/runs` with retries.
3. The collector stores them and publishes a `run` event on an in-process `EventBus`, which fans
   out to every `/api/stream` Server-Sent Events subscriber. The dashboard prepends the run to its
   live feed and refreshes KPIs.

## Failure detection

`DetectionPipeline` loads every run as a `TraceView` (ordered tool calls, LLM calls, errors,
final answer) and computes, per run:

1. **Rule hits.** Each rule returns a severity in [0, 1]. Severities combine with a noisy-OR, so
   several weak signals add up but one strong signal is enough. Harmless patterns (a recovered
   tool error, polling a job with changing output, a hedged answer) are kept at low severity so
   they do not trigger on their own.
2. **Judge score.** The heuristic judge checks whether the numbers and proper names in the final
   answer appear in tool outputs (groundedness), whether the answer addresses the task, and
   whether it is empty or a refusal. The Claude judge returns the same fields through a JSON
   schema. A score below 0.75 maps to a failure probability.
3. **Signature text** made of rule names, error types, tool sequence and judge reason is embedded
   (sentence-transformers, or TF-IDF + truncated SVD when model weights are unavailable), reduced
   with UMAP (PCA fallback) to 5 dimensions for HDBSCAN and 2 for the map, and clustered.
   c-TF-IDF over each cluster's signatures names it.
4. **Final risk** = noisy-OR of rules and judge, blended with the flag rate of the run's cluster
   (weight 0.3). Runs above 0.5 are flagged.

`evaluate()` compares flags with labels and reports precision, recall, F1, an ablation of the
four signal combinations, and recall per failure category.

## Regression testing

`build_cases()` takes flagged runs (or labelled failures), dedupes by task and failure category,
and writes assertions: the expected answer, the tools that should be called, a tool-call budget,
and "none of these hard rules fire". `run_suite()` replays every case on a version for N trials
with seeds `base_seed + trial`, so baseline and candidate see the same randomness; any agent can
be plugged in through the `AgentAdapter` protocol. `compare()` builds the paired 2×2 table and
applies the gate policy.

## Why SQLite

One file, zero setup, WAL mode for concurrent readers while the collector writes, and the JSON1
functions cover the dashboard's aggregate queries (for example, counting rule hits with
`json_each`). The `Store` class is the only module that talks SQL, so moving to Postgres or
ClickHouse means replacing one class.
