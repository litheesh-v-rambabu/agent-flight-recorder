from fastapi.testclient import TestClient

from afr.agents import SimulatedAgent, build_tasks
from afr.server.app import create_app
from afr.storage import Store
from afr.tracing import MemoryExporter, Recorder


def _payload():
    exp = MemoryExporter()
    SimulatedAgent("v1.0", lambda c: Recorder(exp, clock=c)).run(build_tasks()[0], seed=0, start_time=100.0)
    return {"run": exp.runs[0], "spans": exp.spans}


def test_ingest_and_query():
    store = Store()
    client = TestClient(create_app(store))
    p = _payload()
    r = client.post("/v1/runs", json=p)
    assert r.status_code == 201
    run_id = p["run"]["run_id"]
    runs = client.get("/api/runs").json()
    assert runs[0]["run_id"] == run_id
    detail = client.get(f"/api/runs/{run_id}").json()
    assert len(detail["spans"]) == len(p["spans"])
    stats = client.get("/api/stats").json()
    assert stats["totals"]["runs"] == 1
    assert client.get("/api/timeseries").json()[0]["runs"] == 1
    assert client.get("/api/runs/nope").status_code == 404


def test_health():
    client = TestClient(create_app(Store()))
    assert client.get("/api/health").json()["ok"] is True


def test_label_and_analysis_endpoints():
    store = Store()
    client = TestClient(create_app(store))
    p = _payload()
    client.post("/v1/runs", json=p)
    rid = p["run"]["run_id"]
    assert client.post(f"/api/runs/{rid}/label", json={"is_failure": True, "category": "wrong_answer"}).json()["ok"]
    assert store.query("SELECT labeler FROM labels")[0]["labeler"] == "human"
    assert client.get("/api/analysis").json() == {"available": False}
    assert client.get("/api/versions").json() == ["v1.0"]


def test_dashboard_is_served():
    from fastapi.testclient import TestClient

    from afr.server.app import create_app
    from afr.storage import Store

    c = TestClient(create_app(Store(":memory:")))
    r = c.get("/")
    assert r.status_code == 200 and "AGENT FLIGHT RECORDER" in r.text
    assert c.get("/static/app.js").status_code == 200
    assert c.get("/static/styles.css").status_code == 200
