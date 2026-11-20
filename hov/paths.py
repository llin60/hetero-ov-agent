"""Repository paths. Run artifacts go under runs/ (gitignored) unless HOV_RUNS overrides it."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MODEL = "/opt/models/Qwen3.5-2B-FP16"


def root() -> Path:
    return Path(__file__).resolve().parents[1]


def runs_dir() -> Path:
    return Path(os.environ.get("HOV_RUNS") or root() / "runs")


def default_model() -> str:
    return os.environ.get("HOV_MODEL", DEFAULT_MODEL)
