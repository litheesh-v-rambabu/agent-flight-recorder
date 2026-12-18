"""Optional auto-instrumentation for real LLM clients.

``instrument_anthropic(client, recorder)`` wraps ``client.messages.create`` so every call made
inside a recorded run becomes an ``llm`` span with model, token usage, stop reason and cost.
"""
from __future__ import annotations

import functools
from typing import Any

from afr.tracing.recorder import Recorder, current_run


def instrument_anthropic(client: Any, recorder: Recorder) -> Any:
    """Instrument ``client.messages.create`` and, when present, ``client.beta.messages.create``."""
    targets = [client.messages]
    beta = getattr(client, "beta", None)
    if beta is not None and getattr(beta, "messages", None) is not None:
        targets.append(beta.messages)
    for messages in targets:
        _wrap(messages, recorder)
    return client


def _wrap(messages: Any, recorder: Recorder) -> None:
    original = messages.create
    if getattr(original, "_afr_wrapped", False):
        return

    @functools.wraps(original)
    def create(*args: Any, **kwargs: Any) -> Any:
        if current_run() is None:
            return original(*args, **kwargs)
        model = kwargs.get("model")
        with recorder.span(f"anthropic.messages.create", kind="llm", model=model,
                           input={"messages": kwargs.get("messages"), "system": kwargs.get("system"),
                                  "tools": [t.get("name") for t in kwargs.get("tools", []) if isinstance(t, dict)]}) as span:
            response = original(*args, **kwargs)
            usage = getattr(response, "usage", None)
            span.set_usage(getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0,
                           model=getattr(response, "model", model))
            blocks = []
            for block in getattr(response, "content", []) or []:
                if getattr(block, "type", None) == "text":
                    blocks.append({"type": "text", "text": block.text})
                elif getattr(block, "type", None) == "thinking" and getattr(block, "thinking", ""):
                    blocks.append({"type": "thinking", "summary": block.thinking})
                elif getattr(block, "type", None) == "tool_use":
                    blocks.append({"type": "tool_use", "name": block.name, "input": block.input})
            span.set_output(blocks)
            span.set_attr(stop_reason=getattr(response, "stop_reason", None))
            if getattr(response, "stop_reason", None) == "refusal":
                span.fail("model refused the request")
            return response

    create._afr_wrapped = True  # type: ignore[attr-defined]
    messages.create = create
