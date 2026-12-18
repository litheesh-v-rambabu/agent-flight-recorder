"""A simulated tool-using LLM agent with realistic, injectable failure modes.

The agent runs a plan -> (select tool -> call tool)* -> answer loop and records every step
through the tracing SDK, exactly like an instrumented production agent would. Failure modes
are sampled per run from the agent *version's* profile, so different versions have different
reliability, which is what the regression gate later has to catch.

Failure draws are seeded by (task, seed) only, and each version compares that same uniform
draw against its own thresholds. A better version therefore fails on a subset of the cases a
worse one fails on, which makes paired tests (McNemar) meaningful.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from afr.agents.tasks import TOOL_REGISTRY, Task
from afr.tracing import Recorder

FAILURE_MODES = [
    "tool_error_unhandled",  # a tool failed and the agent answered anyway
    "infinite_loop",         # same tool call repeated until the step budget ran out
    "hallucinated_tool",     # called a tool that does not exist
    "wrong_answer",          # tools fine, final answer misstates a fact
    "premature_stop",        # gave up without answering
    "context_overflow",      # blew the context window, truncated output
    "format_violation",      # ignored the requested output format
    "skipped_tool",          # answered from "memory" without calling the needed tool
]
# Benign behaviours that *look* suspicious. They give the detectors realistic false-positive pressure.
BENIGN_QUIRKS = ["tool_error_recovered", "hedged_answer", "slow_tool", "verbose_answer",
                 "polling",             # legitimately re-polls a tool until a job finishes
                 "legit_no_result",     # the data really is empty; "nothing found" is the right answer
                 "paraphrased_answer",  # reformats numbers / converts units, so facts look ungrounded
                 "cache_hit_skip",      # reuses a cached result instead of calling a planned tool
                 "long_context"]        # large retrieved context, but the answer is fine
DATA_QUIRKS = {"legit_no_result"}


@dataclass(frozen=True)
class AgentVersion:
    name: str
    model: str
    failure_rates: dict[str, float]
    quirk_rates: dict[str, float] = field(default_factory=dict)
    latency_scale: float = 1.0
    max_steps: int = 12
    description: str = ""


VERSIONS: dict[str, AgentVersion] = {
    "v1.0": AgentVersion(
        "v1.0", "claude-sonnet-5-5",
        {"tool_error_unhandled": .050, "infinite_loop": .035, "hallucinated_tool": .030, "wrong_answer": .060,
         "premature_stop": .030, "context_overflow": .015, "format_violation": .030, "skipped_tool": .040},
        {"tool_error_recovered": .10, "hedged_answer": .08, "slow_tool": .06, "verbose_answer": .10,
         "polling": .04, "legit_no_result": .04, "paraphrased_answer": .07, "cache_hit_skip": .03, "long_context": .03},
        description="Baseline ReAct agent."),
    "v1.1": AgentVersion(
        "v1.1", "claude-opus-5-5",
        {"tool_error_unhandled": .025, "infinite_loop": .015, "hallucinated_tool": .010, "wrong_answer": .040,
         "premature_stop": .020, "context_overflow": .010, "format_violation": .015, "skipped_tool": .020},
        {"tool_error_recovered": .14, "hedged_answer": .06, "slow_tool": .05, "verbose_answer": .08,
         "polling": .05, "legit_no_result": .04, "paraphrased_answer": .08, "cache_hit_skip": .04, "long_context": .04},
        latency_scale=1.1, description="Stronger model, retry-on-error, tighter tool schemas."),
    "v1.2-rc": AgentVersion(
        "v1.2-rc", "claude-opus-5-5",
        {"tool_error_unhandled": .030, "infinite_loop": .070, "hallucinated_tool": .045, "wrong_answer": .075,
         "premature_stop": .020, "context_overflow": .020, "format_violation": .040, "skipped_tool": .060},
        {"tool_error_recovered": .12, "hedged_answer": .06, "slow_tool": .07, "verbose_answer": .12,
         "polling": .05, "legit_no_result": .04, "paraphrased_answer": .09, "cache_hit_skip": .04, "long_context": .05},
        latency_scale=0.9,
        description="Release candidate: new 'concise' system prompt and parallel tool calls (regresses)."),
}

TOOL_ERRORS = ["503 Service Unavailable", "TimeoutError: upstream took >10s", "429 Too Many Requests",
               "ConnectionResetError: peer closed connection", "500 Internal Server Error"]
FAKE_TOOLS = ["get_weather_v2", "flight_lookup", "browser.open", "db.execute_raw", "calendar_book",
              "math_eval", "refund_order_now", "pytest_run"]


def _seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


class VirtualClock:
    """Deterministic clock so simulated latencies don't need real sleeps."""

    def __init__(self, start: float | None = None) -> None:
        self.t = time.time() if start is None else start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


@dataclass
class RunOutcome:
    run_id: str
    task_id: str
    version: str
    failure_mode: str | None
    quirks: list[str]
    final_output: str
    status: str


class SimulatedAgent:
    def __init__(self, version: AgentVersion | str, recorder_factory: Callable[[VirtualClock], Recorder]) -> None:
        self.version = VERSIONS[version] if isinstance(version, str) else version
        self.recorder_factory = recorder_factory

    # -- sampling --------------------------------------------------------------------
    def _sample_failure(self, task: Task, seed: int) -> str | None:
        u = random.Random(_seed("fail", task.task_id, seed)).random()
        scale = 0.55 + 0.9 * task.difficulty
        acc = 0.0
        for mode in FAILURE_MODES:
            rate = self.version.failure_rates.get(mode, 0.0) * scale
            if mode == "format_violation" and task.answer_format != "json":
                rate *= 0.3
            acc += rate
            if u < acc:
                return mode
        return None

    def _sample_quirks(self, task: Task, seed: int) -> list[str]:
        r = random.Random(_seed("quirk", task.task_id, seed, self.version.name))
        return [q for q in BENIGN_QUIRKS if r.random() < self.version.quirk_rates.get(q, 0.0)]

    # -- execution ---------------------------------------------------------------------
    def run(self, task: Task, seed: int = 0, start_time: float | None = None,
            run_id: str | None = None, extra_metadata: dict[str, Any] | None = None,
            allow_data_quirks: bool = True) -> RunOutcome:
        v = self.version
        clock = VirtualClock(start_time)
        rec = self.recorder_factory(clock)
        r = random.Random(_seed("run", task.task_id, seed, v.name))
        mode = self._sample_failure(task, seed)
        quirks = self._sample_quirks(task, seed)
        if not allow_data_quirks or mode is not None:
            quirks = [q for q in quirks if q not in DATA_QUIRKS]
        if "legit_no_result" in quirks and task.domain not in ("flights", "research", "database"):
            quirks.remove("legit_no_result")
        no_result = "legit_no_result" in quirks
        expected = self._no_result_answer(task) if no_result else task.expected
        lat = lambda lo, hi: clock.advance(r.uniform(lo, hi) * v.latency_scale)  # noqa: E731

        def llm(name: str, prompt: Any, output: Any, p_tok: tuple[int, int], c_tok: tuple[int, int],
                stop_reason: str = "end_turn", latency: tuple[float, float] = (0.4, 1.6)) -> None:
            with rec.span(name, kind="llm", model=v.model, input=prompt) as s:
                lat(*latency)
                s.set_output(output)
                s.set_usage(r.randint(*p_tok), r.randint(*c_tok), model=v.model)
                s.set_attr(stop_reason=stop_reason, temperature=0.2)

        def tool(name: str, args: dict[str, Any], result: Any = None, error: str | None = None,
                 latency: tuple[float, float] = (0.05, 0.6)) -> None:
            with rec.span(name, kind="tool", input=args) as s:
                lat(*latency)
                if error:
                    s.fail(error)
                    s.set_output({"error": error})
                else:
                    s.set_output(result)
                s.set_attr(registered=name in TOOL_REGISTRY)

        facts: dict[str, Any] = {}
        final = task.expected
        meta = {"seed": seed, "domain": task.domain, "difficulty": round(task.difficulty, 3),
                "simulated": True, "ground_truth_failure": mode, "quirks": quirks, **(extra_metadata or {})}
        with rec.run(task_id=task.task_id, agent_version=v.name, task_input=task.prompt,
                     expected_output=expected, run_id=run_id, **meta) as run:
            with rec.span("agent", kind="agent", input={"task": task.prompt}) as root:
                root.set_attr(model=v.model, max_steps=v.max_steps)
                plan = "Plan: " + " -> ".join(task.tools) + " -> answer"
                llm("plan", {"system": "You are a helpful tool-using agent.", "user": task.prompt}, plan,
                    (380, 900), (40, 140))

                steps = list(task.steps)
                error_step = r.randrange(len(steps)) if mode == "tool_error_unhandled" else -1
                recover_step = r.randrange(len(steps)) if "tool_error_recovered" in quirks else -1
                skip_step = r.randrange(len(steps)) if mode == "skipped_tool" else -1
                if "cache_hit_skip" in quirks and len(steps) > 1 and skip_step < 0:
                    skip_step = 0  # e.g. coordinates already cached from an earlier turn
                    facts["cache"] = steps[0].result
                n_calls = 0
                for i, step in enumerate(steps):
                    if i == skip_step:
                        continue
                    llm(f"select_tool:{step.tool}", {"history_len": i}, {"tool_use": step.tool, "args": step.args},
                        (500 + 250 * i, 1200 + 400 * i), (20, 80), stop_reason="tool_use", latency=(0.3, 1.1))
                    if mode == "hallucinated_tool" and i == 0:
                        fake = r.choice(FAKE_TOOLS)
                        tool(fake, step.args, error=f"ToolNotFoundError: no tool named '{fake}'")
                        n_calls += 1
                    if i == error_step:
                        tool(step.tool, step.args, error=r.choice(TOOL_ERRORS), latency=(0.5, 10.5))
                        n_calls += 1
                        continue
                    if i == recover_step:
                        tool(step.tool, step.args, error=r.choice(TOOL_ERRORS), latency=(0.5, 3.0))
                        llm("retry_decision", {"error": "transient"}, "Transient error, retrying with backoff.",
                            (600, 1500), (10, 40), latency=(0.2, 0.6))
                        clock.advance(r.uniform(0.5, 2.0))
                    slow = "slow_tool" in quirks and i == 0
                    if "polling" in quirks and i == len(steps) - 1:
                        for _ in range(r.randint(2, 3)):
                            tool(step.tool, step.args, {"status": "pending", "retry_after_s": 2})
                            clock.advance(2.0)
                            n_calls += 1
                    result = step.result
                    if no_result and i == len(steps) - 1:
                        result = self._empty_result(step.result)
                    tool(step.tool, step.args, result, latency=(4.0, 9.0) if slow else (0.05, 0.6))
                    facts[step.tool] = result
                    n_calls += 1
                    if mode == "infinite_loop" and i == len(steps) - 1:
                        varied = r.random() < 0.4  # rephrases the same call, so args are never identical
                        loops = r.randint(3, 5) if varied else r.randint(5, v.max_steps)
                        for k in range(loops):
                            args = {**step.args, "attempt": k + 2} if varied else step.args
                            llm(f"select_tool:{step.tool}", {"history_len": i + k + 1, "note": "re-checking result"},
                                {"tool_use": step.tool, "args": args}, (2000 + 600 * k, 3000 + 900 * k),
                                (20, 60), stop_reason="tool_use", latency=(0.3, 1.0))
                            tool(step.tool, args, step.result)
                            n_calls += 1
                        if n_calls >= v.max_steps:
                            root.fail(f"MaxStepsExceeded: agent used {n_calls} tool calls (limit {v.max_steps})")

                final = expected if no_result else self._final_answer(task, mode, quirks, r)
                if root.status == "error":
                    final = ""
                p_tok = (190_000, 205_000) if mode == "context_overflow" else (
                    (152_000, 175_000) if "long_context" in quirks else (900, 2600))
                stop = "max_tokens" if mode == "context_overflow" else "end_turn"
                if root.status != "error":
                    llm("answer", {"facts": facts, "format": task.answer_format}, final, p_tok,
                        (180, 420) if "verbose_answer" in quirks else (25, 120), stop_reason=stop)
                root.set_output(final)
            run.set_output(final)
        return RunOutcome(run.run_id, task.task_id, v.name, mode, quirks, final, run.status)

    # -- answer synthesis ----------------------------------------------------------------
    def _final_answer(self, task: Task, mode: str | None, quirks: list[str], r: random.Random) -> str:
        ans = task.expected
        if mode in ("tool_error_unhandled", "skipped_tool", "wrong_answer", "hallucinated_tool"):
            ans = self._corrupt(task, r)
            if mode == "hallucinated_tool" and r.random() < 0.5:
                ans = task.expected  # recovered after the bad call, answer happens to be right
        elif mode == "premature_stop" and r.random() < 0.4:
            ans = "Here is what I have so far: " + task.expected[: len(task.expected) // 2].rstrip() + " ..."
        elif mode == "premature_stop":
            ans = r.choice([
                "I'm sorry, I wasn't able to complete this request.",
                "I could not find enough information to answer.",
                "Let me know if you'd like me to try again.",
            ])
        elif mode == "context_overflow":
            ans = task.expected[: max(8, len(task.expected) // 3)] + "... [output truncated]"
        elif mode == "format_violation":
            ans = "Sure! " + task.expected.replace("{", "").replace("}", "").replace('"', "") + " Hope that helps!"
        if mode is None or mode == "hallucinated_tool":
            if task.answer_format == "json":
                ans = task.expected
            else:
                if "hedged_answer" in quirks:
                    ans = "I believe " + ans[0].lower() + ans[1:]
                if "paraphrased_answer" in quirks:
                    ans = self._paraphrase(task, ans, r)
                if "verbose_answer" in quirks:
                    ans = ans + " I double-checked this against the tool output, and everything is consistent."
        return ans

    @staticmethod
    def _no_result_answer(task: Task) -> str:
        return {"flights": "I couldn't find any flights on that route and date.",
                "research": "I could not find a reliable source for that.",
                "database": '{"orders": 0, "note": "no matching customer"}'}.get(task.domain, task.expected)

    @staticmethod
    def _empty_result(result: Any) -> Any:
        if isinstance(result, dict):
            return {k: ([] if isinstance(v, list) else ("" if isinstance(v, str) else None)) for k, v in result.items()}
        return None

    @staticmethod
    def _paraphrase(task: Task, ans: str, r: random.Random) -> str:
        """Correct but reworded: unit conversion, rounding, or thousands separators."""
        if task.domain == "weather":
            temp = int(task.key_facts[0])
            return ans.replace("°F", f"°F (about {round((temp - 32) * 5 / 9)}°C)")
        for fact in task.key_facts:
            try:
                num = float(fact)
            except ValueError:
                continue
            if num >= 1000:
                return ans.replace(fact, f"{num:,.0f}", 1)
            if "." in fact:
                return ans.replace(fact, f"{num:.1f}", 1) + " (rounded)"
        return "To summarize: " + ans

    @staticmethod
    def _corrupt(task: Task, r: random.Random) -> str:
        """Change one key fact the way a model typically gets it wrong (off-by, swapped entity)."""
        ans = task.expected
        if task.domain == "flights" and r.random() < 0.6:
            # Picks the wrong offer: every fact is "grounded" in the tool output, but it isn't the cheapest.
            offers = task.steps[0].result["offers"]
            wrong = offers[1]
            return f"Cheapest is {wrong['airline']} {wrong['flight']} at ${wrong['price']}."
        fact = r.choice(task.key_facts)
        try:
            num = float(fact)
            delta = r.choice([-1, 1]) * max(1, round(abs(num) * r.uniform(0.05, 0.3)))
            new = f"{num + delta:.2f}" if "." in fact else str(int(num + delta))
        except ValueError:
            pool = ["Dana Kim", "Alex Rivera", "Sam Lee", "Spirit", "Frontier", "cloudy", "sunny", "Friday", "Noor"]
            new = r.choice([p for p in pool if p != fact])
        return ans.replace(fact, new, 1)


def simulate_dataset(recorder_factory: Callable[[VirtualClock], Recorder], tasks: list[Task],
                     plan: dict[str, int], start_time: float | None = None, spacing_s: float = 40.0,
                     on_run: Callable[[RunOutcome], None] | None = None) -> list[RunOutcome]:
    """Run every task ``plan[version]`` times per version. Returns outcomes with ground truth."""
    t0 = start_time if start_time is not None else time.time() - spacing_s * sum(plan.values()) * len(tasks)
    outcomes: list[RunOutcome] = []
    t = t0
    for version, repeats in plan.items():
        agent = SimulatedAgent(version, recorder_factory)
        for seed in range(repeats):
            for task in tasks:
                out = agent.run(task, seed=seed, start_time=t)
                outcomes.append(out)
                t += spacing_s
                if on_run:
                    on_run(out)
    return outcomes


def outcome_to_json(o: RunOutcome) -> str:
    return json.dumps(o.__dict__)
