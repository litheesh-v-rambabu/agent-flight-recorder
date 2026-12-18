"""LLM-as-judge scoring.

Two interchangeable judges share one interface, ``score(trace) -> JudgeResult``:

* ``HeuristicJudge`` (default, free, offline): checks whether the facts in the final answer are
  grounded in what the tools actually returned, whether it answers the task, and whether it
  refuses or hedges. It mimics what a judge prompt asks a model to check.
* ``AnthropicJudge``: asks Claude to grade the trace against a rubric and return JSON. Used
  automatically when Anthropic credentials are configured (``AFR_JUDGE=anthropic`` forces it).
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Protocol

from afr.detection.rules import GIVE_UP, HEDGE
from afr.detection.trace_view import TraceView, as_text, salient_names, salient_numbers

log = logging.getLogger("afr.judge")


@dataclass
class JudgeResult:
    score: float  # 1.0 = clearly correct and grounded, 0.0 = clearly failed
    reason: str
    judge: str


class Judge(Protocol):
    name: str

    def score(self, trace: TraceView) -> JudgeResult: ...


class HeuristicJudge:
    name = "heuristic"

    def score(self, t: TraceView) -> JudgeResult:
        answer = t.final
        if not answer:
            return JudgeResult(0.0, "No final answer was produced.", self.name)
        if GIVE_UP.search(answer) and len(answer) < 160:
            return JudgeResult(0.1, "The agent gave up instead of answering.", self.name)
        if "truncated" in answer.lower():
            return JudgeResult(0.15, "The answer is cut off.", self.name)

        evidence = t.evidence_text() + " " + t.task
        nums = [n for n in salient_numbers(answer) if len(n) > 0]
        names = salient_names(answer)
        claims = nums + names
        if not claims:
            grounded = 0.6  # nothing checkable
        else:
            supported = [c for c in claims if c in evidence or c.rstrip("0").rstrip(".") in evidence]
            grounded = len(supported) / len(claims)
        unsupported = [c for c in claims if c not in evidence and c.rstrip("0").rstrip(".") not in evidence]

        score = 0.15 + 0.85 * grounded
        reasons = []
        if unsupported:
            reasons.append(f"claims not supported by tool output: {', '.join(unsupported[:4])}")
        if not t.tool_spans or all(s["status"] == "error" for s in t.tool_spans):
            score -= 0.35
            reasons.append("no successful tool call backs the answer")
        if HEDGE.search(answer):
            score -= 0.08
            reasons.append("answer hedges")
        if len(answer) > 220:
            score -= 0.05
            reasons.append("answer is verbose")
        score = max(0.0, min(1.0, score))
        if not reasons:
            reasons.append("answer is grounded in tool outputs and addresses the task")
        return JudgeResult(round(score, 3), "; ".join(reasons).capitalize() + ".", self.name)


JUDGE_SYSTEM = """You grade the final answer of a tool-using AI agent.
You get the user's task, a condensed trace of the agent's tool calls with their outputs, and the
final answer. Decide whether the run succeeded: the answer must address the task, be supported
by the tool outputs (no invented facts), respect any requested format, and not give up.
Score from 0.0 (clearly failed) to 1.0 (clearly succeeded)."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "reason": {"type": "string"},
    },
    "required": ["score", "verdict", "reason"],
    "additionalProperties": False,
}


class AnthropicJudge:
    """Claude as the judge. Falls back to the heuristic judge on any API problem."""

    name = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", max_trace_chars: int = 6000) -> None:
        import anthropic  # optional dependency: pip install agent-flight-recorder[llm]

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_trace_chars = max_trace_chars
        self.fallback = HeuristicJudge()

    def _condense(self, t: TraceView) -> str:
        lines = []
        for s in t.spans:
            if s["kind"] == "tool":
                out = s.get("error") if s["status"] == "error" else as_text(s.get("output"))
                lines.append(f"- tool {s['name']}({as_text(s.get('input'))[:200]}) -> [{s['status']}] {out[:300]}")
        text = "\n".join(lines)
        return text[: self.max_trace_chars]

    def score(self, t: TraceView) -> JudgeResult:
        prompt = (f"<task>\n{t.task}\n</task>\n<trace>\n{self._condense(t)}\n</trace>\n"
                  f"<final_answer>\n{t.final}\n</final_answer>")
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=1024,
                system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            if response.stop_reason == "refusal":
                return self.fallback.score(t)
            text = next(b.text for b in response.content if b.type == "text")
            data = json.loads(text)
            return JudgeResult(float(max(0.0, min(1.0, data["score"]))), data["reason"], f"anthropic:{self.model}")
        except (self.anthropic.APIStatusError, self.anthropic.APIConnectionError) as exc:
            log.warning("anthropic judge failed (%s); using heuristic judge for %s", exc, t.run_id)
        except (json.JSONDecodeError, KeyError, StopIteration) as exc:
            log.warning("anthropic judge returned unusable output (%s) for %s", exc, t.run_id)
        return self.fallback.score(t)


def _has_anthropic_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return False


def get_judge(kind: str = "auto", model: str = "claude-opus-5-5") -> Judge:
    if kind == "heuristic":
        return HeuristicJudge()
    if kind == "anthropic" or (kind == "auto" and _has_anthropic_credentials()):
        try:
            return AnthropicJudge(model=model)
        except ImportError:
            log.warning("anthropic package not installed; using heuristic judge")
    return HeuristicJudge()
