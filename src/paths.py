"""Shared repository paths and environment helpers for DistractionBench."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_DIR = ROOT / "protocol"
DATA_DIR = ROOT / "data"
TRACES_DIR = DATA_DIR / "traces"
SCORES_DIR = DATA_DIR / "scores"
RESULTS_DIR = ROOT / "results"


def require_env(name: str) -> str:
    """Return a non-empty environment variable or raise a clear setup error."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def aws_region() -> str:
    return (os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1").strip()
