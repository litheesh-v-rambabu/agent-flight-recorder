"""High-level operations shared by the CLI and the API: analyze, build suites, gate releases."""
from __future__ import annotations

import time
import uuid
from typing import Any, Callable

from afr.config import get_settings
from afr.detection.evaluation import evaluate
from afr.detection.pipeline import DetectionConfig, DetectionPipeline
from afr.regression.gate import GatePolicy, compare, to_markdown
from afr.regression.runner import AgentAdapter, run_suite
from afr.regression.testcases import build_cases, load_cases
from afr.storage import Store


def analyze(store: Store, config: DetectionConfig | None = None, embedder: Any = None) -> dict[str, Any]:
    s = get_settings()
    cfg = config or DetectionConfig(judge=s.judge, judge_model=s.judge_model, embedder=s.embedder,
                                    sbert_model=s.sbert_model)
    report = DetectionPipeline(store, cfg, embedder=embedder).run()
    evaluation = evaluate(store, report, threshold=cfg.threshold)
    payload = {"meta": report.meta, "clusters": report.clusters, "evaluation": evaluation,
               "created_at": time.time()}
    store.save_analysis(uuid.uuid4().hex[:12], payload["created_at"], payload)
    return payload


def gate(store: Store, baseline: str, candidate: str, trials: int = 3, source: str = "detections",
         rebuild_cases: bool = True, adapter: AgentAdapter | None = None,
         progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    s = get_settings()
    cases = build_cases(store, source=source) if rebuild_cases or not load_cases(store) else load_cases(store)
    if not cases:
        raise ValueError("no failed traces to build regression cases from; run `afr analyze` first")
    base = run_suite(cases, baseline, trials=trials, adapter=adapter, progress=progress)
    cand = run_suite(cases, candidate, trials=trials, adapter=adapter, progress=progress)
    report = compare(baseline, candidate, base, cand, GatePolicy(max_drop=s.gate_max_drop, alpha=s.gate_alpha))
    report["markdown"] = to_markdown(report)
    store.save_report(report["report_id"], baseline, candidate, report["created_at"], report["verdict"], report)
    return report
