"""Runtime configuration, read from environment variables with sane defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    db_path: Path = field(default_factory=lambda: Path(os.environ.get("AFR_DB", "data/flight_recorder.db")))
    server_url: str = field(default_factory=lambda: os.environ.get("AFR_SERVER", "http://127.0.0.1:8000"))
    judge: str = field(default_factory=lambda: os.environ.get("AFR_JUDGE", "auto"))  # auto | heuristic | anthropic
    judge_model: str = field(default_factory=lambda: os.environ.get("AFR_JUDGE_MODEL", "claude-opus-5-5"))
    embedder: str = field(default_factory=lambda: os.environ.get("AFR_EMBEDDER", "auto"))  # auto | sbert | tfidf
    sbert_model: str = field(default_factory=lambda: os.environ.get("AFR_SBERT_MODEL", "all-MiniLM-L6-v2"))
    gate_max_drop: float = field(default_factory=lambda: _env_float("AFR_GATE_MAX_DROP", 0.07))
    gate_alpha: float = field(default_factory=lambda: _env_float("AFR_GATE_ALPHA", 0.05))


def get_settings() -> Settings:
    return Settings()
