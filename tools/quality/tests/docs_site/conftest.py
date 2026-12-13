"""Shared pytest fixtures for docs-site tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.quality.tests.docs_site.results_test_support import git
from tools.quality.tests.native_toolchains.fixture_host_support import stage_fixture_git


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Create an isolated SHA-1 Git repository for synthetic preview results tests."""
    git(tmp_path, "init", "--object-format=sha1", "-q")
    stage_fixture_git(tmp_path)
    return tmp_path
