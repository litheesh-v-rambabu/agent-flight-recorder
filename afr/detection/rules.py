"""Deterministic rule checks over a trace. Cheap, precise, explainable."""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Callable

from afr.detection.trace_view import TraceView, as_text


@dataclass
class RuleHit:
    rule: str
    severity: float  # 0..1, how strongly this alone implies failure
    evidence: str

    def to_dict(self) -> dict:
        return asdict(self)


GIVE_UP = re.compile(r"(i'?m sorry|i (was|am) (not|un)able|could not (find|complete)|can'?t help|try again)", re.I)
HEDGE = re.compile(r"\b(i believe|i think|probably|might be|not sure)\b", re.I)

Rule = Callable[[TraceView], list[RuleHit]]
RULES: list[Rule] = []


def rule(fn: Rule) -> Rule:
    RULES.append(fn)
    return fn


@rule
def unhandled_tool_error(t: TraceView) -> list[RuleHit]:
    hits = []
    tools = t.tool_spans
    for i, s in enumerate(tools):
        if s["status"] != "error" or "ToolNotFound" in (s.get("error") or ""):
            continue
        recovered = any(later["name"] == s["name"] and later["status"] == "ok" for later in tools[i + 1:])
        if recovered:
            hits.append(RuleHit("tool_error_recovered", 0.15, f"{s['name']} failed then succeeded on retry"))
        else:
            hits.append(RuleHit("unhandled_tool_error", 0.9, f"{s['name']}: {s.get('error')}"))
    return hits


@rule
def unknown_tool(t: TraceView) -> list[RuleHit]:
    return [RuleHit("unknown_tool", 0.8, f"called unregistered tool '{s['name']}'")
            for s in t.tool_spans
            if (s.get("attributes") or {}).get("registered") is False or "ToolNotFound" in (s.get("error") or "")]


@rule
def repeated_tool_call(t: TraceView) -> list[RuleHit]:
    counts = Counter((s["name"], as_text(s.get("input"))) for s in t.tool_spans)
    hits = []
    for (name, _), n in counts.items():
        if n >= 5:
            hits.append(RuleHit("tool_loop", 0.95, f"{name} called {n}x with identical args"))
        elif n >= 3:
            hits.append(RuleHit("tool_loop", 0.7, f"{name} called {n}x with identical args"))
    return hits


@rule
def step_budget(t: TraceView) -> list[RuleHit]:
    root = t.root
    if root and root["status"] == "error" and "MaxSteps" in (root.get("error") or ""):
        return [RuleHit("step_budget_exceeded", 1.0, root["error"])]
    return []


@rule
def give_up_or_empty(t: TraceView) -> list[RuleHit]:
    if not t.final:
        return [RuleHit("empty_answer", 0.9, "final output is empty")]
    if GIVE_UP.search(t.final) and len(t.final) < 160:
        return [RuleHit("gave_up", 0.85, t.final[:120])]
    return []


@rule
def truncated(t: TraceView) -> list[RuleHit]:
    hits = []
    for s in t.llm_spans:
        if (s.get("attributes") or {}).get("stop_reason") == "max_tokens":
            hits.append(RuleHit("truncated_output", 0.85, f"{s['name']} stopped at max_tokens"))
        if (s.get("prompt_tokens") or 0) > 150_000:
            hits.append(RuleHit("context_blowup", 0.5, f"{s['name']} prompt had {s['prompt_tokens']:,} tokens"))
    return hits


@rule
def format_check(t: TraceView) -> list[RuleHit]:
    if "json" not in t.task.lower() or not t.final:
        return []
    try:
        json.loads(t.final)
        return []
    except json.JSONDecodeError:
        return [RuleHit("format_violation", 0.8, "task asked for JSON but the answer does not parse")]


@rule
def skipped_planned_tool(t: TraceView) -> list[RuleHit]:
    planned = t.plan_tools()
    called = {s["name"] for s in t.tool_spans}
    missing = [p for p in planned if p not in called]
    if missing:
        return [RuleHit("skipped_planned_tool", 0.55, f"planned but never called: {', '.join(missing)}")]
    return []


@rule
def soft_signals(t: TraceView) -> list[RuleHit]:
    hits = []
    if t.duration > 25:
        hits.append(RuleHit("slow_run", 0.15, f"run took {t.duration:.1f}s"))
    if HEDGE.search(t.final):
        hits.append(RuleHit("hedged_answer", 0.1, "answer hedges"))
    return hits


def run_rules(t: TraceView) -> list[RuleHit]:
    hits: list[RuleHit] = []
    for r in RULES:
        hits.extend(r(t))
    return hits


def rule_score(hits: list[RuleHit]) -> float:
    """Noisy-OR combination: independent pieces of evidence reinforce each other."""
    p_ok = 1.0
    for h in hits:
        p_ok *= 1 - h.severity
    return 1 - p_ok
