"""Shared pytest fixtures for hardware-configuration validation tests."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from kamerton_quality.hardware_config import format_pretty_json

REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_FILES = (
    "hardware-data-types.schema.json",
    "hardware-catalog.schema.json",
    "hardware-device.schema.json",
)
JsonMutator = Callable[[Path, Callable[[dict[str, object]], None]], None]


def _write_pretty(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(format_pretty_json(payload), encoding="utf-8")


@pytest.fixture
def repo_root() -> Path:
    """Repository checkout root containing real schemas and hardware data."""

    return REPO_ROOT


@pytest.fixture
def mutate_json() -> JsonMutator:
    """Fixture helper to mutate one JSON object in place with deterministic formatting."""

    def _apply(path: Path, mutator: Callable[[dict[str, object]], None]) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        mutator(payload)
        _write_pretty(path, payload)

    return _apply


@pytest.fixture
def hardware_repo(tmp_path: Path) -> Path:
    """Isolated copy of real hardware schemas and data files for negative controls."""

    schemas_dst = tmp_path / "benchmarks/schemas"
    schemas_dst.mkdir(parents=True)
    for filename in _SCHEMA_FILES:
        shutil.copy2(REPO_ROOT / "benchmarks/schemas" / filename, schemas_dst / filename)
    shutil.copytree(REPO_ROOT / "benchmarks/hardware", tmp_path / "benchmarks/hardware")
    return tmp_path
