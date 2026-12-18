"""Assertions a regression test case checks against a fresh trace."""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from afr.detection.rules import run_rules
from afr.detection.trace_view import TraceView, salient_names, salient_numbers


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace(",", ""))


def answer_matches_expected(t: TraceView, expected: str) -> tuple[bool, str]:
    """Every number and proper name in the expected answer must appear in the actual answer."""
    keys = salient_numbers(expected) + salient_names(expected)
    if not keys:
        ok = _norm(expected) in _norm(t.final)
        return ok, "" if ok else "answer differs from expected"
    actual = _norm(t.final)
    missing = [k for k in keys if _norm(k) not in actual]
    return not missing, f"missing expected facts: {', '.join(missing)}" if missing else ""


def calls_tools(t: TraceView, tools: list[str]) -> tuple[bool, str]:
    called = {s["name"] for s in t.tool_spans if s["status"] == "ok"}
    missing = [x for x in tools if x not in called]
    return not missing, f"never successfully called: {', '.join(missing)}" if missing else ""


def no_rule(t: TraceView, rules: list[str]) -> tuple[bool, str]:
    hits = [h for h in run_rules(t) if h.rule in rules]
    return not hits, "; ".join(f"{h.rule}: {h.evidence}" for h in hits)


def max_tool_calls(t: TraceView, n: int) -> tuple[bool, str]:
    k = len(t.tool_spans)
    return k <= n, f"{k} tool calls > limit {n}" if k > n else ""


def valid_json(t: TraceView) -> tuple[bool, str]:
    try:
        json.loads(t.final)
        return True, ""
    except json.JSONDecodeError:
        return False, "answer is not valid JSON"


CHECKS: dict[str, Callable[..., tuple[bool, str]]] = {
    "answer_matches_expected": lambda t, a: answer_matches_expected(t, a["expected"]),
    "calls_tools": lambda t, a: calls_tools(t, a["tools"]),
    "no_rule": lambda t, a: no_rule(t, a["rules"]),
    "max_tool_calls": lambda t, a: max_tool_calls(t, a["n"]),
    "valid_json": lambda t, a: valid_json(t),
}


def check(t: TraceView, assertions: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    failures = []
    for a in assertions:
        ok, why = CHECKS[a["type"]](t, a)
        if not ok:
            failures.append(f"{a['type']}: {why}")
    return not failures, failures
