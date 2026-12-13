"""Shared status-bearing engine-registry row builders for isolated quality tests."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from kamerton_quality.architecture_edges.architecture_edges_fixtures import fixture_engine_row


def write_engine_registry(root: Path, engine_ids: Sequence[str]) -> Path:
    """Write a validated status-bearing spec/engines.json fixture and its contained doc file."""
    doc_path = root / "README.md"
    if not doc_path.exists():
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text("Fixture engine documentation.\n", encoding="utf-8")
    target = root / "spec/engines.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"engines": [fixture_engine_row(name) for name in engine_ids]}),
        encoding="utf-8",
    )
    return target
