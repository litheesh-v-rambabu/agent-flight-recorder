import time

from afr.storage import Store


def test_run_and_span_roundtrip():
    store = Store()
    store.upsert_run({"run_id": "r1", "task_id": "t1", "agent_version": "v1", "started_at": time.time(),
                      "metadata": {"seed": 1}})
    store.insert_spans([
        {"span_id": "s1", "run_id": "r1", "kind": "llm", "name": "plan", "started_at": 1.0, "ended_at": 2.0,
         "input": {"prompt": "hi"}, "prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.01},
        {"span_id": "s2", "run_id": "r1", "parent_id": "s1", "kind": "tool", "name": "search",
         "started_at": 2.0, "ended_at": 3.0, "output": {"hits": 3}},
    ])
    store.finish_run("r1")
    run = store.get_run("r1")
    assert run["n_spans"] == 2
    assert run["total_tokens"] == 15
    assert run["metadata"] == {"seed": 1}
    spans = store.get_spans("r1")
    assert [s["name"] for s in spans] == ["plan", "search"]
    assert spans[0]["input"] == {"prompt": "hi"}


def test_upsert_keeps_existing_fields():
    store = Store()
    store.upsert_run({"run_id": "r1", "task_id": "t1", "agent_version": "v1", "started_at": 1.0,
                      "task_input": "q"})
    store.upsert_run({"run_id": "r1", "task_id": "t1", "agent_version": "v1", "started_at": 1.0,
                      "status": "ok", "final_output": "a"})
    run = store.get_run("r1")
    assert run["task_input"] == "q" and run["status"] == "ok" and run["final_output"] == "a"
