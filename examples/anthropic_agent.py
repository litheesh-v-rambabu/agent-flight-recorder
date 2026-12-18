"""A real Claude tool-use agent, recorded by Agent Flight Recorder.

Every model call becomes an ``llm`` span (tokens, cost, stop reason) and every tool call a
``tool`` span, streamed to the collector so the run shows up live in the dashboard.

    pip install -e ".[llm]"
    ant auth login            # or set ANTHROPIC_API_KEY
    afr serve &               # dashboard on http://127.0.0.1:8000
    python examples/anthropic_agent.py "Is it warmer in Lisbon or Oslo right now, and by how much?"
"""
from __future__ import annotations

import json
import math
import sys

import anthropic

from afr.tracing import HTTPExporter, Recorder, instrument_anthropic, set_default_recorder, trace

MODEL = "claude-opus-5-5"
recorder = Recorder(HTTPExporter("http://127.0.0.1:8000"), agent_name="claude-weather-agent")
set_default_recorder(recorder)
client = instrument_anthropic(anthropic.Anthropic(), recorder)

FAKE_WEATHER = {"lisbon": (19.0, "sunny"), "oslo": (-3.0, "light snow"), "berlin": (4.0, "overcast"),
                "tokyo": (12.0, "clear"), "new york": (6.0, "windy")}


@trace(kind="tool")
def get_weather(city: str) -> dict:
    temp, sky = FAKE_WEATHER.get(city.lower(), (15.0, "unknown"))
    return {"city": city, "temp_c": temp, "conditions": sky}


@trace(kind="tool")
def calculator(expression: str) -> dict:
    allowed = {k: getattr(math, k) for k in ("sqrt", "log", "exp", "fabs")}
    return {"expression": expression, "result": eval(expression, {"__builtins__": {}}, allowed)}  # noqa: S307 demo only


TOOLS = [
    {"name": "get_weather", "description": "Current weather for a city.", "strict": True,
     "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
                      "additionalProperties": False}},
    {"name": "calculator", "description": "Evaluate an arithmetic expression.", "strict": True,
     "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"],
                      "additionalProperties": False}},
]
IMPL = {"get_weather": get_weather, "calculator": calculator}


def run_agent(question: str, max_turns: int = 8) -> str:
    with recorder.run(task_id="adhoc", agent_version="claude-agent-0.1", task_input=question) as run:
        messages: list = [{"role": "user", "content": question}]
        for _ in range(max_turns):
            resp = client.beta.messages.create(
                model=MODEL,
                max_tokens=4096,
                tools=TOOLS,
                messages=messages,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # route refusals to a fallback model chosen by the API
            )
            if resp.stop_reason == "refusal":
                answer = "The model declined this request."
                break
            messages.append({"role": "assistant", "content": resp.content})  # keep thinking blocks unchanged
            if resp.stop_reason != "tool_use":
                answer = "".join(b.text for b in resp.content if b.type == "text")
                break
            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    try:
                        out = IMPL[block.name](**block.input)
                        results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(out)})
                    except Exception as exc:  # noqa: BLE001
                        results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(exc), "is_error": True})
            messages.append({"role": "user", "content": results})
        else:
            answer = "Stopped after reaching the turn limit."
        run.set_output(answer)
    recorder.exporter.flush()
    return answer


if __name__ == "__main__":
    print(run_agent(" ".join(sys.argv[1:]) or "Is it warmer in Lisbon or Oslo right now, and by how much?"))
