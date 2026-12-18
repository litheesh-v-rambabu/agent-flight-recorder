"""`afr` command line: simulate, serve, analyze, label, gate."""
from __future__ import annotations

import json
import logging
import random
import threading
import time
import warnings
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.tree import Tree

from afr.config import get_settings

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Agent Flight Recorder: black-box tracing, failure analysis and release gating for LLM agents.")
console = Console()
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
DEMO_PLAN = {"v1.0": 2, "v1.1": 3, "v1.2-rc": 1}


def _store(db: Optional[Path]):
    from afr.storage import Store

    return Store(db or get_settings().db_path)


def _banner() -> None:
    console.print(Panel.fit("[bold orange1]◉ AGENT FLIGHT RECORDER[/]  [dim]black-box tracing for LLM agents[/]",
                            border_style="orange1"))


@app.command()
def simulate(
    versions: str = typer.Option("v1.0:2,v1.1:3,v1.2-rc:1", help="version:repeats pairs"),
    tasks: int = typer.Option(120, help="number of benchmark tasks"),
    db: Optional[Path] = typer.Option(None, help="SQLite path (default $AFR_DB)"),
    live: bool = typer.Option(False, help="send runs to a running collector over HTTP, in real time"),
    rate: float = typer.Option(2.0, help="runs per second when --live"),
    server: Optional[str] = typer.Option(None, help="collector URL when --live"),
    reset: bool = typer.Option(False, help="wipe the database first"),
) -> None:
    """Generate synthetic agent runs (no API keys needed)."""
    from afr.agents import SimulatedAgent, build_tasks
    from afr.tracing import HTTPExporter, Recorder, SQLiteExporter

    plan = {p.split(":")[0]: int(p.split(":")[1]) for p in versions.split(",")}
    task_list = build_tasks(tasks)
    if live:
        exporter = HTTPExporter(server or get_settings().server_url)
        factory = lambda clock: Recorder(exporter, clock=clock)  # noqa: E731
    else:
        store = _store(db)
        if reset:
            store.reset()
        exporter = SQLiteExporter(store)
        factory = lambda clock: Recorder(exporter, clock=clock)  # noqa: E731
    total = sum(plan.values()) * len(task_list)
    t = time.time() - (0 if live else 40.0 * total)
    with Progress(TextColumn("[orange1]{task.description}"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
                  TimeElapsedColumn(), console=console) as prog:
        bar = prog.add_task("recording runs", total=total)
        for version, repeats in plan.items():
            agent = SimulatedAgent(version, factory)
            for seed in range(repeats):
                order = list(task_list)
                if live:
                    random.Random(seed).shuffle(order)
                for task in order:
                    agent.run(task, seed=seed, start_time=time.time() if live else t)
                    t += 40.0
                    prog.advance(bar)
                    if live:
                        time.sleep(1.0 / rate)
    if live:
        exporter.flush()
    console.print(f"[green]✓[/] recorded {total} runs")


@app.command()
def label(
    db: Optional[Path] = typer.Option(None),
    from_ground_truth: bool = typer.Option(False, "--from-ground-truth",
                                           help="label a sample using the simulator's ground truth"),
    failures: int = typer.Option(100, help="failures to sample (ground-truth mode)"),
    ok: int = typer.Option(150, help="non-failures to sample (ground-truth mode)"),
    n: int = typer.Option(20, help="runs to label interactively"),
    csv: Optional[Path] = typer.Option(None, help="import labels from a CSV with run_id,is_failure,category"),
) -> None:
    """Label runs as failure / ok, interactively, from a CSV, or from simulator ground truth."""
    from afr.detection.evaluation import label_from_ground_truth

    store = _store(db)
    if from_ground_truth:
        k = label_from_ground_truth(store, n_failures=failures, n_ok=ok)
        console.print(f"[green]✓[/] labelled {k} runs from simulator ground truth")
        return
    if csv:
        import csv as _csv

        rows = list(_csv.DictReader(csv.open()))
        store.save_labels([{"run_id": r["run_id"], "is_failure": r["is_failure"].strip().lower() in ("1", "true", "yes"),
                            "category": r.get("category"), "labeler": "human"} for r in rows])
        console.print(f"[green]✓[/] imported {len(rows)} labels")
        return
    pending = store.query(
        """SELECT r.* FROM runs r LEFT JOIN labels l ON l.run_id = r.run_id LEFT JOIN detections d ON d.run_id = r.run_id
           WHERE l.run_id IS NULL ORDER BY ABS(COALESCE(d.score, 0.5) - 0.5) ASC LIMIT ?""", (n,))
    for run in pending:
        _print_run(store, run["run_id"])
        answer = typer.prompt("failure? [y]es / [n]o / [s]kip / [q]uit", default="s")
        if answer.startswith("q"):
            break
        if answer[:1] in "yn":
            cat = typer.prompt("category", default="unknown") if answer.startswith("y") else "ok"
            store.save_labels([{"run_id": run["run_id"], "is_failure": answer.startswith("y"), "category": cat}])


@app.command()
def analyze(db: Optional[Path] = typer.Option(None), judge: Optional[str] = typer.Option(None),
            embedder: Optional[str] = typer.Option(None), threshold: float = typer.Option(0.5)) -> None:
    """Run rule checks, the LLM judge and embedding clustering over all runs."""
    from afr import service
    from afr.detection.pipeline import DetectionConfig

    s = get_settings()
    store = _store(db)
    cfg = DetectionConfig(threshold=threshold, judge=judge or s.judge, judge_model=s.judge_model,
                          embedder=embedder or s.embedder, sbert_model=s.sbert_model)
    with console.status("[orange1]analyzing traces: rules → judge → embeddings → UMAP → HDBSCAN"):
        payload = service.analyze(store, cfg)
    _print_analysis(payload)


def _print_analysis(payload: dict) -> None:
    m = payload["meta"]
    console.print(f"[green]✓[/] analyzed {m['n_runs']} runs in {m['seconds']}s — flagged [bold red]{m['n_flagged']}[/] "
                  f"· judge={m['judge']} · embedder={m['embedder']} · {m['reducer']} + {m['clusterer']} "
                  f"· {m['n_clusters']} clusters")
    ev = payload["evaluation"]
    if ev.get("n_labeled"):
        t = Table(title=f"Detector quality vs {ev['n_labeled']} labelled runs ({ev['n_labeled_failures']} failures)",
                  title_style="bold")
        for col in ("signal", "precision", "recall", "F1", "TP", "FP", "FN"):
            t.add_column(col, justify="right" if col != "signal" else "left")
        for name, r in ev.get("ablation", {"combined": ev["combined"]}).items():
            t.add_row(name.replace("_", " "), f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1']:.2f}",
                      str(r["tp"]), str(r["fp"]), str(r["fn"]))
        console.print(t)
    t = Table(title="Failure clusters", title_style="bold")
    for col in ("id", "size", "flagged", "label"):
        t.add_column(col)
    for c in payload["clusters"][:12]:
        t.add_row(str(c["cluster_id"]), str(c["size"]), f"{c['failure_rate']:.0%}", c["label"])
    console.print(t)


@app.command("eval")
def evaluate_cmd(db: Optional[Path] = typer.Option(None)) -> None:
    """Show detector precision / recall against labelled runs."""
    from afr.detection.evaluation import evaluate

    console.print_json(json.dumps(evaluate(_store(db))))


@app.command("build-tests")
def build_tests(db: Optional[Path] = typer.Option(None), source: str = typer.Option("detections",
                help="detections | labels")) -> None:
    """Convert failed traces into regression test cases."""
    from afr.regression.testcases import build_cases

    cases = build_cases(_store(db), source=source)
    t = Table(title=f"{len(cases)} regression cases")
    t.add_column("case")
    t.add_column("task")
    t.add_column("category")
    t.add_column("assertions")
    for c in cases[:25]:
        t.add_row(c["case_id"], c["task_id"], c["category"], ", ".join(a["type"] for a in c["assertions"]))
    console.print(t)


@app.command("export-tests")
def export_tests(out: Path = typer.Option(Path("tests/regression/test_generated.py")),
                 version: str = typer.Option("v1.1"), db: Optional[Path] = typer.Option(None)) -> None:
    """Write the regression suite as a standalone pytest module."""
    from afr.regression.testcases import build_cases, export_pytest, load_cases

    store = _store(db)
    cases = load_cases(store) or build_cases(store)
    path = export_pytest(cases, out, version=version)
    console.print(f"[green]✓[/] wrote {len(cases)} cases to {path}")


@app.command()
def gate(baseline: str = typer.Option(..., help="currently released version"),
         candidate: str = typer.Option(..., help="version to evaluate"),
         trials: int = typer.Option(3), db: Optional[Path] = typer.Option(None),
         markdown: Optional[Path] = typer.Option(None, help="write a PR-comment style report here"),
         json_out: Optional[Path] = typer.Option(None, "--json", help="write the full report as JSON")) -> None:
    """Replay the regression suite on two versions and block the release on a >7-point drop."""
    from afr import service

    store = _store(db)
    with Progress(TextColumn("[orange1]{task.description}"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
                  console=console) as prog:
        bar = prog.add_task(f"replaying suite on {baseline} and {candidate}", total=None)

        def progress(i: int, n: int) -> None:
            prog.update(bar, total=2 * n, advance=1)

        report = service.gate(store, baseline, candidate, trials=trials, progress=progress)
    _print_gate(report)
    if markdown:
        markdown.write_text(report["markdown"])
    if json_out:
        json_out.write_text(json.dumps(report, indent=2, default=str))
    if report["verdict"] == "BLOCK":
        raise typer.Exit(code=1)


def _print_gate(r: dict) -> None:
    color = {"PASS": "green", "WARN": "yellow", "BLOCK": "red"}[r["verdict"]]
    b, c = r["baseline_pass"], r["candidate_pass"]
    body = (f"[bold]{r['reason']}[/]\n\n"
            f"baseline  {r['baseline']:<8} {b['rate']:6.1%}  CI [{b['low']:.1%}, {b['high']:.1%}]\n"
            f"candidate {r['candidate']:<8} {c['rate']:6.1%}  CI [{c['low']:.1%}, {c['high']:.1%}]\n"
            f"Δ = {r['delta'] * 100:+.1f} pts  (95% CI {r['delta_ci'][0] * 100:+.1f} … {r['delta_ci'][1] * 100:+.1f})\n"
            f"McNemar: regressed={r['contingency']['regressed']} fixed={r['contingency']['fixed']} "
            f"p={r['mcnemar']['p_value']:.2g} ({r['mcnemar']['method']})\n"
            f"{r['n_cases']} cases × {r['trials']} trials")
    console.print(Panel(body, title=f"[bold {color}]RELEASE GATE: {r['verdict']}[/]", border_style=color))


@app.command()
def runs(limit: int = 20, version: Optional[str] = None, db: Optional[Path] = typer.Option(None)) -> None:
    """List recent runs."""
    store = _store(db)
    t = Table()
    for col in ("run", "task", "version", "status", "spans", "tokens", "flag", "cluster"):
        t.add_column(col)
    for r in store.list_runs(limit=limit, version=version):
        flag = "[red]FAIL[/]" if r.get("detected_failure") else ("[green]ok[/]" if r.get("detected_failure") == 0 else "-")
        t.add_row(r["run_id"], r["task_id"], r["agent_version"], r["status"], str(r["n_spans"]),
                  f"{r['total_tokens']:,}", flag, r.get("cluster_label") or "")
    console.print(t)


def _print_run(store, run_id: str) -> None:
    run = store.get_run(run_id)
    if not run:
        console.print(f"[red]no run {run_id}[/]")
        raise typer.Exit(1)
    spans = store.get_spans(run_id)
    t0 = run["started_at"]
    tree = Tree(f"[bold orange1]{run['task_id']}[/] [dim]{run_id} · {run['agent_version']}[/]\n"
                f"[white]{run['task_input']}[/]")
    nodes = {None: tree}
    colors = {"agent": "magenta", "llm": "cyan", "tool": "yellow"}
    for s in spans:
        dur = ((s["ended_at"] or s["started_at"]) - s["started_at"]) * 1000
        status = "[red]✗[/]" if s["status"] == "error" else "[green]✓[/]"
        extra = f" [red]{s['error']}[/]" if s.get("error") else ""
        tok = f" [dim]{s['prompt_tokens'] + s['completion_tokens']:,} tok[/]" if s["kind"] == "llm" else ""
        label = (f"{status} [{colors.get(s['kind'], 'white')}]{s['kind']}[/] {s['name']} "
                 f"[dim]+{s['started_at'] - t0:.2f}s {dur:.0f}ms[/]{tok}{extra}")
        parent = nodes.get(s["parent_id"], tree)
        nodes[s["span_id"]] = parent.add(label)
    console.print(tree)
    console.print(f"[bold]final:[/] {run['final_output']}\n[dim]expected:[/] {run['expected_output']}")


@app.command()
def show(run_id: str, db: Optional[Path] = typer.Option(None)) -> None:
    """Print one run as a span tree."""
    _print_run(_store(db), run_id)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, db: Optional[Path] = typer.Option(None)) -> None:
    """Start the collector API and the live dashboard."""
    import uvicorn

    from afr.server.app import create_app

    console.print(f"[orange1]◉[/] dashboard on [bold]http://{host}:{port}[/]   API docs at http://{host}:{port}/docs")
    uvicorn.run(create_app(_store(db)), host=host, port=port, log_level="warning")


@app.command()
def demo(
    db: Optional[Path] = typer.Option(None),
    host: str = "127.0.0.1",
    port: int = 8000,
    live: bool = typer.Option(True, help="keep streaming new runs into the dashboard"),
    serve_ui: bool = typer.Option(True, "--serve/--no-serve", help="start the dashboard at the end"),
    rate: float = typer.Option(1.5, help="live runs per second"),
) -> None:
    """One command: record ~720 runs, label, analyze, gate two releases, then open the live dashboard."""
    from afr import service
    from afr.agents import build_tasks
    from afr.agents.simulator import simulate_dataset
    from afr.detection.evaluation import label_from_ground_truth
    from afr.tracing import Recorder, SQLiteExporter

    logging.basicConfig(level=logging.ERROR)
    _banner()
    store = _store(db)
    store.reset()
    tasks = build_tasks(120)
    total = sum(DEMO_PLAN.values()) * len(tasks)
    with Progress(TextColumn("[orange1]{task.description}"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
                  TimeElapsedColumn(), console=console) as prog:
        bar = prog.add_task("1/4 recording agent runs", total=total)
        simulate_dataset(lambda clock: Recorder(SQLiteExporter(store), clock=clock), tasks, DEMO_PLAN,
                         on_run=lambda _o: prog.advance(bar))
    console.print(f"[green]✓[/] {total} runs · {len(tasks)} tasks · {store.scalar('SELECT COUNT(*) FROM spans'):,} spans")
    k = label_from_ground_truth(store)
    console.print(f"[green]✓[/] 2/4 labelled {k} runs (100 failures + 150 ok) from simulator ground truth")
    with console.status("[orange1]3/4 detecting failures: rules → judge → embeddings → UMAP → HDBSCAN"):
        payload = service.analyze(store)
    _print_analysis(payload)
    for baseline, candidate in (("v1.0", "v1.1"), ("v1.1", "v1.2-rc")):
        with console.status(f"[orange1]4/4 release gate {candidate} vs {baseline}"):
            report = service.gate(store, baseline, candidate, trials=3)
        _print_gate(report)
    if not serve_ui:
        return
    if live:
        threading.Thread(target=_live_feed, args=(f"http://{host}:{port}", rate), daemon=True).start()
    serve(host=host, port=port, db=db)


def _live_feed(url: str, rate: float) -> None:
    """Stream fresh runs of the release candidate into the running server, like production traffic."""
    import httpx

    from afr.agents import SimulatedAgent, build_tasks
    from afr.tracing import HTTPExporter, Recorder

    for _ in range(100):
        try:
            httpx.get(f"{url}/api/health", timeout=1)
            break
        except Exception:  # noqa: BLE001
            time.sleep(0.2)
    exporter = HTTPExporter(url)
    tasks = build_tasks(120)
    rng = random.Random()
    seed = 100
    while True:
        version = rng.choices(["v1.1", "v1.2-rc"], weights=[3, 1])[0]
        agent = SimulatedAgent(version, lambda clock: Recorder(exporter, clock=clock))
        agent.run(rng.choice(tasks), seed=seed, start_time=time.time())
        seed += 1
        time.sleep(1.0 / rate)


if __name__ == "__main__":
    app()
