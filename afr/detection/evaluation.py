"""Measure detectors against labelled runs: precision, recall, F1, per-category recall, ablations."""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from afr.detection.pipeline import DetectionReport
from afr.storage import Store


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "tp": tp, "fp": fp, "fn": fn}


def label_from_ground_truth(store: Store, n_failures: int = 100, n_ok: int = 150, seed: int = 13) -> int:
    """Create a labelled evaluation set from the simulator's ground truth.

    This stands in for human labelling in the offline demo. Real deployments label runs with
    ``afr label`` or by importing a CSV; the evaluation code is identical either way.
    """
    rows = store.query("SELECT run_id, metadata FROM runs")
    fails = [r for r in rows if (r["metadata"] or {}).get("ground_truth_failure")]
    oks = [r for r in rows if r["metadata"] and "ground_truth_failure" in r["metadata"]
           and not r["metadata"]["ground_truth_failure"]]
    rng = random.Random(seed)
    picked = rng.sample(fails, min(n_failures, len(fails))) + rng.sample(oks, min(n_ok, len(oks)))
    store.save_labels([{
        "run_id": r["run_id"], "is_failure": bool(r["metadata"]["ground_truth_failure"]),
        "category": r["metadata"]["ground_truth_failure"] or "ok", "labeler": "simulator-ground-truth",
    } for r in picked])
    return len(picked)


def evaluate(store: Store, report: DetectionReport | None = None, threshold: float = 0.5) -> dict[str, Any]:
    labels = {r["run_id"]: r for r in store.query("SELECT * FROM labels")}
    if report is not None:
        det = {r["run_id"]: r for r in report.rows}
    else:
        det = {r["run_id"]: r for r in store.query("SELECT * FROM detections")}
    ids = [rid for rid in labels if rid in det]
    if not ids:
        return {"n_labeled": 0}

    def score(pred_fn) -> dict[str, float]:
        tp = fp = fn = tn = 0
        for rid in ids:
            y = bool(labels[rid]["is_failure"])
            yhat = bool(pred_fn(det[rid]))
            tp += y and yhat
            fp += (not y) and yhat
            fn += y and (not yhat)
            tn += (not y) and (not yhat)
        out = prf(tp, fp, fn)
        out["tn"] = tn
        return out

    has_parts = "pre_score" in next(iter(det.values()))
    result: dict[str, Any] = {
        "n_labeled": len(ids),
        "n_labeled_failures": sum(1 for rid in ids if labels[rid]["is_failure"]),
        "combined": score(lambda d: d["is_failure"]),
    }
    if has_parts:
        result["ablation"] = {
            "rules_only": score(lambda d: d["rule_score"] >= threshold),
            "judge_only": score(lambda d: d["judge_prob"] >= threshold),
            "rules_plus_judge": score(lambda d: d["pre_score"] >= threshold),
            "rules_judge_clusters": result["combined"],
        }
    per_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for rid in ids:
        lab = labels[rid]
        if lab["is_failure"]:
            per_cat[lab["category"] or "unknown"][1] += 1
            per_cat[lab["category"] or "unknown"][0] += int(det[rid]["is_failure"])
    result["recall_by_category"] = {k: {"caught": v[0], "total": v[1], "recall": round(v[0] / v[1], 3)}
                                    for k, v in sorted(per_cat.items(), key=lambda kv: -kv[1][1])}
    return result
