"""Helpers that turn raw run + span rows into the views detectors need."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str, sort_keys=True)


@dataclass
class TraceView:
    run: dict[str, Any]
    spans: list[dict[str, Any]]

    @property
    def run_id(self) -> str:
        return self.run["run_id"]

    @property
    def final(self) -> str:
        return as_text(self.run.get("final_output")).strip()

    @property
    def task(self) -> str:
        return as_text(self.run.get("task_input"))

    def of_kind(self, kind: str) -> list[dict[str, Any]]:
        return [s for s in self.spans if s["kind"] == kind]

    @property
    def tool_spans(self) -> list[dict[str, Any]]:
        return self.of_kind("tool")

    @property
    def llm_spans(self) -> list[dict[str, Any]]:
        return self.of_kind("llm")

    @property
    def root(self) -> dict[str, Any] | None:
        roots = self.of_kind("agent")
        return roots[0] if roots else None

    def evidence_text(self) -> str:
        """Everything the tools returned (successful outputs only)."""
        return " ".join(as_text(s.get("output")) for s in self.tool_spans if s["status"] == "ok")

    def plan_tools(self) -> list[str]:
        for s in self.llm_spans:
            out = as_text(s.get("output"))
            if s["name"] == "plan" and "->" in out:
                body = out.split(":", 1)[-1]
                return [p.strip() for p in body.split("->") if p.strip() and p.strip() != "answer"]
        return []

    @property
    def duration(self) -> float:
        if self.run.get("ended_at") and self.run.get("started_at"):
            return self.run["ended_at"] - self.run["started_at"]
        return 0.0


_NUM = re.compile(r"(?<![\w.])\$?(\d+(?:\.\d+)?)")
_PROPER = re.compile(r"\b([A-Z][a-z]{2,}(?:\s[A-Z][a-z]+)?)\b")
STOP_PROPER = {"The", "Cheapest", "Booked", "Refunded", "Sure", "Hope", "Let", "Plan", "Reply", "What", "Who",
               "Find", "How", "Run", "Schedule", "Customer", "I'm", "Monday", "Tuesday", "Wednesday", "Thursday",
               "Friday", "Process", "Sorry"}


def salient_numbers(text: str) -> list[str]:
    return _NUM.findall(text)


def salient_names(text: str) -> list[str]:
    return [m for m in _PROPER.findall(text) if m not in STOP_PROPER]
