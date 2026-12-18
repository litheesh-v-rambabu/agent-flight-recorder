"""Minimal example: record any Python agent with the @trace decorator (no LLM key needed)."""
from afr.storage import Store
from afr.tracing import Recorder, SQLiteExporter, set_default_recorder, trace

recorder = Recorder(SQLiteExporter(Store("data/flight_recorder.db")), agent_name="my-agent")
set_default_recorder(recorder)


@trace(kind="tool")
def search(query: str) -> list[str]:
    return [f"result for {query}"]


@trace(kind="llm", name="summarize")
def summarize(docs: list[str]) -> str:
    return f"Found {len(docs)} document(s)."


with recorder.run(task_id="demo-1", agent_version="my-agent-0.1", task_input="find docs") as run:
    run.set_output(summarize(search("flight recorder")))
print("recorded; open the dashboard with: afr serve")
