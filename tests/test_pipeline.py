import warnings

from afr.agents import build_tasks
from afr.agents.simulator import simulate_dataset
from afr.detection.embeddings import TfidfEmbedder
from afr.detection.evaluation import evaluate, label_from_ground_truth, prf
from afr.detection.pipeline import DetectionConfig, DetectionPipeline
from afr.storage import Store
from afr.tracing import Recorder, SQLiteExporter

warnings.filterwarnings("ignore")


def test_prf():
    assert prf(8, 2, 2) == {"precision": 0.8, "recall": 0.8, "f1": 0.8, "tp": 8, "fp": 2, "fn": 2}
    assert prf(0, 0, 0)["f1"] == 0


def test_pipeline_end_to_end_small():
    store = Store()
    tasks = build_tasks(40)
    simulate_dataset(lambda c: Recorder(SQLiteExporter(store), clock=c), tasks, {"v1.0": 2, "v1.2-rc": 1})
    n = label_from_ground_truth(store, n_failures=20, n_ok=30)
    assert n > 20
    rep = DetectionPipeline(store, DetectionConfig(judge="heuristic", min_cluster_size=5),
                            embedder=TfidfEmbedder()).run()
    assert rep.meta["n_runs"] == 120
    assert store.scalar("SELECT COUNT(*) FROM detections") == 120
    ev = evaluate(store, rep)
    assert ev["combined"]["precision"] > 0.5 and ev["combined"]["recall"] > 0.4
    assert set(ev["ablation"]) == {"rules_only", "judge_only", "rules_plus_judge", "rules_judge_clusters"}
