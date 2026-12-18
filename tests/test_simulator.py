from collections import Counter

from afr.agents import SimulatedAgent, build_tasks
from afr.agents.simulator import VERSIONS
from afr.storage import Store
from afr.tracing import Recorder, SQLiteExporter


def make(store):
    return lambda clock: Recorder(SQLiteExporter(store), clock=clock)


def test_tasks_are_deterministic():
    a, b = build_tasks(), build_tasks()
    assert len(a) == 120
    assert [t.expected for t in a] == [t.expected for t in b]
    assert len({t.domain for t in a}) == 8


def test_run_records_span_tree():
    store = Store()
    agent = SimulatedAgent("v1.1", make(store))
    task = build_tasks()[1]
    out = agent.run(task, seed=3, start_time=1_000.0)
    spans = store.get_spans(out.run_id)
    kinds = Counter(s["kind"] for s in spans)
    assert kinds["agent"] == 1 and kinds["llm"] >= 2 and kinds["tool"] >= 1
    root = next(s for s in spans if s["kind"] == "agent")
    assert all(s["parent_id"] == root["span_id"] for s in spans if s["kind"] != "agent")
    run = store.get_run(out.run_id)
    assert run["metadata"]["ground_truth_failure"] == out.failure_mode
    assert run["ended_at"] > run["started_at"]


def test_same_seed_is_reproducible():
    s1, s2 = Store(), Store()
    task = build_tasks()[5]
    o1 = SimulatedAgent("v1.0", make(s1)).run(task, seed=1, start_time=0)
    o2 = SimulatedAgent("v1.0", make(s2)).run(task, seed=1, start_time=0)
    assert (o1.failure_mode, o1.final_output) == (o2.failure_mode, o2.final_output)


def test_better_version_fails_on_subset():
    tasks = build_tasks()
    worse = SimulatedAgent("v1.2-rc", make(Store()))
    better = SimulatedAgent("v1.1", make(Store()))
    w = {(t.task_id, s) for t in tasks for s in range(3) if worse._sample_failure(t, s)}
    b = {(t.task_id, s) for t in tasks for s in range(3) if better._sample_failure(t, s)}
    assert len(w) > len(b)
    assert len(b - w) / max(1, len(b)) < 0.15


def test_failure_rates_ordered():
    tasks = build_tasks()
    rates = {}
    for name in VERSIONS:
        agent = SimulatedAgent(name, make(Store()))
        n = sum(1 for t in tasks for s in range(5) if agent._sample_failure(t, s))
        rates[name] = n / (len(tasks) * 5)
    assert rates["v1.1"] < rates["v1.0"] < rates["v1.2-rc"]
