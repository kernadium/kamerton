"""Fixtures for the release learning check controls; every route here is fake."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from kamerton_benchmark.storage.store import FileStore

from learning.learning_fake_route import LEARNS, STALLS
from learning.learning_task_support import LearningBank
from learning.learning_task_support import learning_bank as build_bank


@pytest.fixture
def learning_store(tmp_path: Path) -> Iterator[FileStore]:
    store = FileStore(tmp_path / "state")
    try:
        yield store
    finally:
        store.close()


@pytest.fixture
def learning_bank(tmp_path: Path, learning_store: FileStore) -> LearningBank:
    return build_bank(tmp_path, learning_store, LEARNS)


@pytest.fixture
def stalled_bank(tmp_path: Path, learning_store: FileStore) -> LearningBank:
    return build_bank(tmp_path, learning_store, STALLS)
