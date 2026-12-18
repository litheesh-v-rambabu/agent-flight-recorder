from typer.testing import CliRunner

from afr.cli import app


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("AFR_JUDGE", "heuristic")
    monkeypatch.setenv("AFR_EMBEDDER", "tfidf")
    db = str(tmp_path / "afr.db")
    r = CliRunner()
    assert r.invoke(app, ["simulate", "--versions", "v1.0:1,v1.2-rc:1", "--tasks", "40", "--db", db]).exit_code == 0
    assert r.invoke(app, ["label", "--from-ground-truth", "--failures", "10", "--ok", "10", "--db", db]).exit_code == 0
    res = r.invoke(app, ["analyze", "--db", db])
    assert res.exit_code == 0, res.output
    assert "Failure clusters" in res.output
    res = r.invoke(app, ["gate", "--baseline", "v1.0", "--candidate", "v1.0", "--trials", "1", "--db", db])
    assert res.exit_code == 0 and "PASS" in res.output
    assert r.invoke(app, ["runs", "--limit", "5", "--db", db]).exit_code == 0
