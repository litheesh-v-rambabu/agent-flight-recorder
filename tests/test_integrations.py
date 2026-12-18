from types import SimpleNamespace

from afr.tracing import MemoryExporter, Recorder
from afr.tracing.integrations import instrument_anthropic


class FakeMessages:
    def create(self, **kwargs):
        return SimpleNamespace(
            model=kwargs["model"], stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=120, output_tokens=30),
            content=[SimpleNamespace(type="text", text="hello")],
        )


def test_instrument_anthropic_records_llm_span():
    exp = MemoryExporter()
    rec = Recorder(exp)
    client = SimpleNamespace(messages=FakeMessages())
    instrument_anthropic(client, rec)
    with rec.run(task_id="t", agent_version="v"):
        client.messages.create(model="claude-opus-5-5", max_tokens=100, messages=[{"role": "user", "content": "hi"}])
    span = exp.spans[0]
    assert span["kind"] == "llm" and span["model"] == "claude-opus-5-5"
    assert span["prompt_tokens"] == 120 and span["output"][0]["text"] == "hello"
