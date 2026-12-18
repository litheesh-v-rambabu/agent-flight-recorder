"""End-to-end failure detection over everything in the store.

score = noisy_or(rule evidence, judge evidence), then refined by the failure density of the
run's embedding cluster. A run is flagged when the final score crosses ``threshold``.
"""
from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from afr.detection.clustering import cluster_signatures
from afr.detection.embeddings import Embedder, get_embedder
from afr.detection.judge import Judge, JudgeResult, get_judge
from afr.detection.rules import RuleHit, rule_score, run_rules
from afr.detection.trace_view import TraceView
from afr.storage import Store

log = logging.getLogger("afr.pipeline")


def judge_failure_prob(score: float) -> float:
    """Map a judge quality score to failure evidence: >=0.75 is no evidence, 0 is strong evidence."""
    return 0.9 * max(0.0, (0.75 - score) / 0.75)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def signature(t: TraceView, hits: list[RuleHit], jr: JudgeResult) -> str:
    """A compact text description of *how* a run went wrong, used for embedding/clustering."""
    parts = []
    for h in hits:
        parts.append(f"rule_{h.rule}")
    for s in t.tool_spans:
        if s["status"] == "error":
            err = (s.get("error") or "").split(":")[0]
            parts.append(f"tool_error {_slug(err)}")
    for s in t.llm_spans:
        stop = (s.get("attributes") or {}).get("stop_reason")
        if stop == "max_tokens":
            parts.append("stop_max_tokens truncated")
    if jr.score < 0.75:
        parts.append(re.sub(r"[^a-zA-Z ]", " ", jr.reason.split(":")[0]).lower())
    if not parts:
        parts.append("clean run grounded answer no issues")
    return " ".join(parts)


@dataclass
class DetectionConfig:
    threshold: float = 0.5
    cluster_weight: float = 0.3
    min_cluster_size: int = 8
    judge: str = "auto"
    judge_model: str = "claude-opus-5-5"
    embedder: str = "auto"
    sbert_model: str = "all-MiniLM-L6-v2"


@dataclass
class DetectionReport:
    rows: list[dict[str, Any]]
    clusters: list[dict[str, Any]]
    meta: dict[str, Any] = field(default_factory=dict)


class DetectionPipeline:
    def __init__(self, store: Store, config: DetectionConfig | None = None, judge: Judge | None = None,
                 embedder: Embedder | None = None) -> None:
        self.store = store
        self.cfg = config or DetectionConfig()
        self.judge = judge or get_judge(self.cfg.judge, self.cfg.judge_model)
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder(self.cfg.embedder, self.cfg.sbert_model)
        return self._embedder

    def load(self, run_ids: list[str] | None = None) -> list[TraceView]:
        runs = self.store.query("SELECT * FROM runs ORDER BY started_at")
        if run_ids is not None:
            wanted = set(run_ids)
            runs = [r for r in runs if r["run_id"] in wanted]
        spans_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in self.store.query("SELECT * FROM spans ORDER BY started_at, rowid"):
            spans_by_run[s["run_id"]].append(s)
        return [TraceView(r, spans_by_run[r["run_id"]]) for r in runs]

    def run(self, run_ids: list[str] | None = None, persist: bool = True) -> DetectionReport:
        t0 = time.time()
        traces = self.load(run_ids)
        if not traces:
            return DetectionReport([], [], {"n_runs": 0})
        rows, sigs = [], []
        for t in traces:
            hits = run_rules(t)
            jr = self.judge.score(t)
            r_score = rule_score(hits)
            j_prob = judge_failure_prob(jr.score)
            pre = 1 - (1 - r_score) * (1 - j_prob)
            rows.append({"run_id": t.run_id, "rule_hits": [h.to_dict() for h in hits], "rule_score": r_score,
                         "judge_score": jr.score, "judge_reason": jr.reason, "judge_prob": j_prob,
                         "pre_score": pre})
            sigs.append(signature(t, hits, jr))

        emb = self.embedder.encode(sigs)
        cres = cluster_signatures(emb, sigs, min_cluster_size=self.cfg.min_cluster_size)
        members: dict[int, list[int]] = defaultdict(list)
        for i, cid in enumerate(cres.labels.tolist()):
            members[cid].append(i)
        density = {cid: float(np.mean([rows[i]["pre_score"] >= self.cfg.threshold for i in idx]))
                   for cid, idx in members.items() if cid != -1}

        now = time.time()
        w = self.cfg.cluster_weight
        for i, row in enumerate(rows):
            cid = int(cres.labels[i])
            signal = density.get(cid, row["pre_score"])  # noise points keep their own evidence
            score = (1 - w) * row["pre_score"] + w * signal
            row.update(score=round(score, 4), is_failure=int(score >= self.cfg.threshold), cluster_id=cid,
                       cluster_label=cres.names.get(cid, "unclustered"), x=float(cres.coords[i][0]),
                       y=float(cres.coords[i][1]), signature=sigs[i], analyzed_at=now)

        clusters = []
        for cid, idx in sorted(members.items(), key=lambda kv: -len(kv[1])):
            clusters.append({
                "cluster_id": cid, "label": cres.names.get(cid, "unclustered"), "size": len(idx),
                "failure_rate": round(float(np.mean([rows[i]["is_failure"] for i in idx])), 3),
                "example_runs": [rows[i]["run_id"] for i in idx[:5]],
            })
        if persist:
            self.store.save_detections(rows)
        meta = {"n_runs": len(rows), "n_flagged": sum(r["is_failure"] for r in rows), "judge": self.judge.name,
                "embedder": self.embedder.name, "reducer": cres.reducer, "clusterer": cres.clusterer,
                "n_clusters": len(density), "threshold": self.cfg.threshold, "seconds": round(time.time() - t0, 2)}
        log.info("detection: %s", meta)
        return DetectionReport(rows, clusters, meta)
