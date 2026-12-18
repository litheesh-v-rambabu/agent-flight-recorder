"""Compare a candidate agent version with a baseline and decide whether it may ship."""
from __future__ import annotations

import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from afr.regression.runner import CaseResult
from afr.regression.stats import mcnemar, paired_diff_interval, wilson_interval


@dataclass
class GatePolicy:
    max_drop: float = 0.07   # block if the pass rate drops by more than 7 points
    alpha: float = 0.05      # significance level for McNemar's test


def compare(baseline: str, candidate: str, base_results: list[CaseResult], cand_results: list[CaseResult],
            policy: GatePolicy | None = None) -> dict[str, Any]:
    policy = policy or GatePolicy()
    b = {r.key: r for r in base_results}
    c = {r.key: r for r in cand_results}
    keys = sorted(set(b) & set(c))
    n11 = sum(1 for k in keys if b[k].passed and c[k].passed)
    n10 = sum(1 for k in keys if b[k].passed and not c[k].passed)   # regressions
    n01 = sum(1 for k in keys if not b[k].passed and c[k].passed)   # fixes
    n00 = sum(1 for k in keys if not b[k].passed and not c[k].passed)
    n = len(keys)
    base_iv = wilson_interval(n11 + n10, n)
    cand_iv = wilson_interval(n11 + n01, n)
    test = mcnemar(n10, n01)
    diff, lo, hi = paired_diff_interval(n11, n10, n01, n00)

    if diff < -policy.max_drop:
        verdict, reason = "BLOCK", (f"pass rate dropped {abs(diff) * 100:.1f} points "
                                    f"(limit {policy.max_drop * 100:.0f})")
    elif diff < 0 and test.p_value < policy.alpha:
        verdict, reason = "WARN", (f"significant drop of {abs(diff) * 100:.1f} points "
                                   f"(p={test.p_value:.3f}) but within the {policy.max_drop * 100:.0f}-point budget")
    else:
        verdict, reason = "PASS", (f"pass rate changed {diff * 100:+.1f} points; "
                                   f"no regression beyond the {policy.max_drop * 100:.0f}-point budget")

    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "base_pass": 0, "cand_pass": 0})
    for k in keys:
        cat = b[k].category or "uncategorized"
        by_cat[cat]["n"] += 1
        by_cat[cat]["base_pass"] += int(b[k].passed)
        by_cat[cat]["cand_pass"] += int(c[k].passed)
    categories = [{
        "category": cat, "n": v["n"], "baseline": round(v["base_pass"] / v["n"], 3),
        "candidate": round(v["cand_pass"] / v["n"], 3),
        "delta": round((v["cand_pass"] - v["base_pass"]) / v["n"], 3),
    } for cat, v in sorted(by_cat.items(), key=lambda kv: -kv[1]["n"])]

    regressions = sorted({k[0] for k in keys if b[k].passed and not c[k].passed})
    fixes = sorted({k[0] for k in keys if not b[k].passed and c[k].passed})
    examples = [{"case_id": k[0], "trial": k[1], "failures": c[k].failures}
                for k in keys if b[k].passed and not c[k].passed][:10]
    return {
        "report_id": uuid.uuid4().hex[:12], "created_at": time.time(),
        "baseline": baseline, "candidate": candidate, "verdict": verdict, "reason": reason,
        "policy": {"max_drop": policy.max_drop, "alpha": policy.alpha},
        "n_pairs": n, "n_cases": len({k[0] for k in keys}), "trials": max((k[1] for k in keys), default=-1) + 1,
        "baseline_pass": base_iv.to_dict(), "candidate_pass": cand_iv.to_dict(),
        "delta": round(diff, 4), "delta_ci": [round(lo, 4), round(hi, 4)],
        "contingency": {"both_pass": n11, "regressed": n10, "fixed": n01, "both_fail": n00},
        "mcnemar": test.to_dict(), "categories": categories,
        "regressed_cases": regressions, "fixed_cases": fixes, "regression_examples": examples,
    }


def to_markdown(report: dict[str, Any]) -> str:
    icon = {"PASS": "✅", "WARN": "⚠️", "BLOCK": "⛔"}[report["verdict"]]
    b, c = report["baseline_pass"], report["candidate_pass"]
    lines = [
        f"## {icon} Release gate: {report['verdict']} — `{report['candidate']}` vs `{report['baseline']}`",
        "",
        f"**{report['reason']}**",
        "",
        "| | pass rate | 95% Wilson CI |",
        "|---|---|---|",
        f"| baseline `{report['baseline']}` | {b['rate']:.1%} | {b['low']:.1%} – {b['high']:.1%} |",
        f"| candidate `{report['candidate']}` | {c['rate']:.1%} | {c['low']:.1%} – {c['high']:.1%} |",
        "",
        f"- Δ pass rate: **{report['delta'] * 100:+.1f} pts** (95% CI {report['delta_ci'][0] * 100:+.1f} to "
        f"{report['delta_ci'][1] * 100:+.1f})",
        f"- McNemar ({report['mcnemar']['method']}): regressed={report['contingency']['regressed']}, "
        f"fixed={report['contingency']['fixed']}, p={report['mcnemar']['p_value']:.4f}",
        f"- {report['n_cases']} cases × {report['trials']} trials = {report['n_pairs']} paired runs",
        "",
        "| category | n | baseline | candidate | Δ |",
        "|---|---|---|---|---|",
    ]
    for cat in report["categories"]:
        lines.append(f"| {cat['category']} | {cat['n']} | {cat['baseline']:.0%} | {cat['candidate']:.0%} | "
                     f"{cat['delta'] * 100:+.0f} |")
    return "\n".join(lines) + "\n"
