import warnings

from afr.agents import build_tasks
from afr.agents.simulator import simulate_dataset
from afr.detection.embeddings import TfidfEmbedder
from afr.detection.pipeline import DetectionConfig, DetectionPipeline
from afr.regression.gate import GatePolicy, compare, to_markdown
from afr.regression.runner import CaseResult, run_suite
from afr.regression.testcases import build_cases, export_pytest
from afr.storage import Store
from afr.tracing import Recorder, SQLiteExporter

warnings.filterwarnings("ignore")


def _results(pattern):
    return [CaseResult(f"c{i}", "x", 0, p, []) for i, p in enumerate(pattern)]


def test_gate_blocks_big_drop_and_passes_improvement():
    base = _results([True] * 90 + [False] * 10)
    worse = _results([True] * 78 + [False] * 22)
    rep = compare("v1", "v2", base, worse)
    assert rep["verdict"] == "BLOCK" and rep["delta"] < -0.07
    better = _results([True] * 95 + [False] * 5)
    assert compare("v1", "v2", base, better)["verdict"] == "PASS"
    assert "Release gate" in to_markdown(rep)


def test_gate_warns_on_small_significant_drop():
    base = _results([True] * 400 + [False] * 100)
    cand = _results([True] * 375 + [False] * 125)  # -5 points, all discordant pairs are regressions
    rep = compare("v1", "v2", base, cand, GatePolicy(max_drop=0.07))
    assert rep["verdict"] == "WARN"


def test_failed_traces_become_cases_and_gate_runs(tmp_path):
    store = Store()
    simulate_dataset(lambda c: Recorder(SQLiteExporter(store), clock=c), build_tasks(48), {"v1.0": 2})
    DetectionPipeline(store, DetectionConfig(judge="heuristic", min_cluster_size=5), embedder=TfidfEmbedder()).run()
    cases = build_cases(store)
    assert cases and all(c["assertions"] for c in cases)
    base = run_suite(cases, "v1.1", trials=2)
    cand = run_suite(cases, "v1.2-rc", trials=2)
    rep = compare("v1.1", "v1.2-rc", base, cand)
    assert rep["n_pairs"] == 2 * len(cases)
    assert rep["candidate_pass"]["rate"] <= rep["baseline_pass"]["rate"]
    out = export_pytest(cases, tmp_path / "test_generated.py")
    assert out.exists() and (tmp_path / "test_generated.cases.json").exists()
