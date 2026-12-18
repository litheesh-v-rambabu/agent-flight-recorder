from afr.detection.judge import HeuristicJudge, get_judge
from afr.detection.trace_view import TraceView


def t(final, tool_out):
    spans = [{"name": "weather_api", "kind": "tool", "status": "ok", "input": {}, "output": tool_out,
              "attributes": {}}]
    return TraceView({"run_id": "r", "final_output": final, "task_input": "Weather in Austin on Monday?"}, spans)


def test_grounded_answer_scores_high():
    r = HeuristicJudge().score(t("Monday in Austin: 72°F and sunny.", {"temp_f": 72, "condition": "sunny"}))
    assert r.score > 0.8


def test_ungrounded_number_scores_low():
    r = HeuristicJudge().score(t("Monday in Austin: 81°F and sunny.", {"temp_f": 72, "condition": "sunny"}))
    assert r.score < 0.7 and "81" in r.reason


def test_give_up_and_empty():
    assert HeuristicJudge().score(t("", {})).score == 0
    assert HeuristicJudge().score(t("I'm sorry, I could not find enough information.", {})).score < 0.2


def test_auto_without_key_is_heuristic(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert get_judge("auto").name == "heuristic"
