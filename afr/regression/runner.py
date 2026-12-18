"""Replay regression cases against an agent version and evaluate their assertions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from afr.agents.simulator import SimulatedAgent
from afr.agents.tasks import build_tasks, task_index
from afr.detection.trace_view import TraceView
from afr.regression.assertions import check
from afr.tracing import MemoryExporter, Recorder


class AgentAdapter(Protocol):
    """Anything that can run a case and return (run, spans) dicts, e.g. a wrapper around a real agent."""

    def __call__(self, case: dict[str, Any], version: str, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]: ...


_TASKS = None


def simulated_adapter(case: dict[str, Any], version: str, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    global _TASKS
    if _TASKS is None:
        _TASKS = task_index(build_tasks())
    exp = MemoryExporter()
    agent = SimulatedAgent(version, lambda clock: Recorder(exp, clock=clock))
    agent.run(_TASKS[case["task_id"]], seed=seed, start_time=0.0, allow_data_quirks=False,
              extra_metadata={"source": "regression", "case_id": case["case_id"]})
    return exp.runs[0], exp.spans


@dataclass
class CaseResult:
    case_id: str
    category: str
    trial: int
    passed: bool
    failures: list[str]

    @property
    def key(self) -> tuple[str, int]:
        return self.case_id, self.trial


def run_case(case: dict[str, Any], version: str, seed: int = 0,
             adapter: AgentAdapter | None = None) -> tuple[bool, list[str]]:
    run, spans = (adapter or simulated_adapter)(case, version, seed)
    return check(TraceView(run, spans), case["assertions"])


def run_suite(cases: list[dict[str, Any]], version: str, trials: int = 3, base_seed: int = 1000,
              adapter: AgentAdapter | None = None, workers: int = 8,
              progress: Callable[[int, int], None] | None = None) -> list[CaseResult]:
    """Run every case ``trials`` times. Seeds depend only on (trial), so two versions see the same
    conditions and their results can be compared pair by pair."""
    jobs = [(c, t) for c in cases for t in range(trials)]

    def work(job: tuple[dict[str, Any], int]) -> CaseResult:
        case, trial = job
        ok, failures = run_case(case, version, seed=base_seed + trial, adapter=adapter)
        return CaseResult(case["case_id"], case.get("category") or "", trial, ok, failures)

    results: list[CaseResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(work, jobs), 1):
            results.append(res)
            if progress:
                progress(i, len(jobs))
    return results
