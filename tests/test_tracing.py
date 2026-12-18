import asyncio

import pytest

from afr.storage import Store
from afr.tracing import MemoryExporter, Recorder, SQLiteExporter, current_span, trace
from afr.tracing.recorder import set_default_recorder


def test_nested_spans_build_a_tree():
    exp = MemoryExporter()
    rec = Recorder(exp)
    with rec.run(task_id="t1", agent_version="v1", task_input="q") as run:
        with rec.span("agent", kind="agent") as root:
            with rec.span("plan", kind="llm", model="claude-opus-5-5") as llm:
                llm.set_usage(1000, 100)
                assert current_span() is llm
            with rec.span("search", kind="tool") as tool:
                tool.set_output({"hits": 2})
        run.set_output("done")
    assert len(exp.runs) == 1
    spans = {s["name"]: s for s in exp.spans}
    assert spans["plan"]["parent_id"] == root.span_id
    assert spans["search"]["parent_id"] == root.span_id
    assert spans["plan"]["cost_usd"] == pytest.approx((1000 * 4 + 100 * 20) / 1e6)
    assert exp.runs[0]["status"] == "ok"
    assert exp.runs[0]["total_tokens"] == 1100


def test_exception_marks_span_and_run_failed():
    exp = MemoryExporter()
    rec = Recorder(exp)
    with pytest.raises(ValueError):
        with rec.run(task_id="t1", agent_version="v1"):
            with rec.span("tool", kind="tool"):
                raise ValueError("boom")
    assert exp.spans[0]["status"] == "error"
    assert "boom" in exp.spans[0]["error"]
    assert exp.runs[0]["status"] == "error"


def test_trace_decorator_sync_and_async():
    exp = MemoryExporter()
    rec = Recorder(exp)
    set_default_recorder(rec)

    @trace(kind="tool")
    def add(a, b):
        return a + b

    @trace(kind="tool", name="async_mul")
    async def mul(a, b):
        return a * b

    assert add(1, 2) == 3  # outside a run: plain call, no span
    with rec.run(task_id="t", agent_version="v"):
        add(2, 3)
        asyncio.run(mul(3, 4))
    names = [s["name"] for s in exp.spans]
    assert names == ["add", "async_mul"]
    assert exp.spans[0]["input"] == {"a": 2, "b": 3}
    assert exp.spans[1]["output"] == 12


def test_sqlite_exporter_persists():
    store = Store()
    rec = Recorder(SQLiteExporter(store))
    with rec.run(task_id="t", agent_version="v") as run:
        with rec.span("x", kind="llm", model="mock-llm") as s:
            s.set_usage(10, 10)
    assert store.get_run(run.run_id)["n_spans"] == 1
