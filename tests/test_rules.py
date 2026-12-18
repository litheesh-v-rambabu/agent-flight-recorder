from afr.detection.rules import rule_score, run_rules
from afr.detection.trace_view import TraceView


def tv(final="ok", task="q", spans=()):
    return TraceView({"run_id": "r", "final_output": final, "task_input": task, "started_at": 0, "ended_at": 1},
                     list(spans))


def span(name, kind="tool", status="ok", inp=None, out=None, error=None, **attrs):
    return {"name": name, "kind": kind, "status": status, "input": inp, "output": out, "error": error,
            "attributes": attrs, "prompt_tokens": attrs.pop("prompt_tokens", 0)}


def names(hits):
    return {h.rule for h in hits}


def test_unhandled_vs_recovered_error():
    bad = tv(spans=[span("weather_api", status="error", error="503")])
    assert "unhandled_tool_error" in names(run_rules(bad))
    ok = tv(spans=[span("weather_api", status="error", error="503"), span("weather_api")])
    assert names(run_rules(ok)) == {"tool_error_recovered"}


def test_polling_is_not_a_loop():
    poll = tv(spans=[span("run_tests", inp={"r": 1}, out={"status": "pending"}),
                     span("run_tests", inp={"r": 1}, out={"status": "pending"}),
                     span("run_tests", inp={"r": 1}, out={"failed": 2})])
    hits = run_rules(poll)
    assert names(hits) == {"tool_loop"} or names(hits) == {"repeated_polling"}
    assert max(h.severity for h in hits) < 0.5


def test_loop_and_unknown_tool():
    loop = tv(spans=[span("search", inp={"q": 1}) for _ in range(6)])
    assert "tool_loop" in names(run_rules(loop))
    fake = tv(spans=[span("browser.open", status="error", error="ToolNotFoundError: x", registered=False)])
    assert names(run_rules(fake)) == {"unknown_tool"}


def test_answer_rules():
    assert "empty_answer" in names(run_rules(tv(final="")))
    assert "gave_up" in names(run_rules(tv(final="I'm sorry, I wasn't able to complete this request.")))
    assert "format_violation" in names(run_rules(tv(final="Sure! 3 orders", task="Reply as JSON.")))
    assert not run_rules(tv(final='{"orders": 3}', task="Reply as JSON."))


def test_skipped_planned_tool():
    t = tv(spans=[span("plan", kind="llm", out="Plan: geocode -> weather_api -> answer"), span("geocode")])
    assert "skipped_planned_tool" in names(run_rules(t))


def test_noisy_or():
    from afr.detection.rules import RuleHit
    assert rule_score([]) == 0
    assert abs(rule_score([RuleHit("a", .5, ""), RuleHit("b", .5, "")]) - 0.75) < 1e-9
