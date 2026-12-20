"""Shared pytest fixtures for docs-site tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from kamerton_quality.docs_site.facts.engine_catalog import catalog_input_paths
from kamerton_quality.docs_site.facts.fact_sets import fact_input_paths
from kamerton_quality.docs_site.facts.spec_views import spec_input_paths
from kamerton_quality.docs_site.highlight import quoted_input_paths
from kamerton_quality.docs_site.node_tools import TOOLS_ROOT

from tools.quality.tests.docs_site.code_examples_fixture import stage_docs_test_tools
from tools.quality.tests.docs_site.results_test_support import ROOT, git
from tools.quality.tests.native_toolchains.fixture_host_support import stage_fixture_git


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Create an isolated SHA-1 Git repository for synthetic preview results tests."""
    git(tmp_path, "init", "--object-format=sha1", "-q")
    stage_fixture_git(tmp_path)
    return tmp_path


@pytest.fixture(scope="session")
def v010_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Lightweight synthetic v0.1.0 copy of non-code inputs over ROOT for general reader tests."""
    overlay = tmp_path_factory.mktemp("docs-site-v010-root")
    (overlay / "VERSION").write_text("0.1.0\n", encoding="ascii")
    for name in ("LICENSE", "NOTICE"):
        shutil.copy2(ROOT / name, overlay / name)
    for folder in ("benchmarks", "spec", "tools/docs-site", "requirements/docs-site"):
        shutil.copytree(ROOT / folder, overlay / folder)
    for input_path in (
        *spec_input_paths(ROOT),
        *catalog_input_paths(ROOT),
        *fact_input_paths(ROOT),
        *quoted_input_paths(ROOT),
    ):
        relative = input_path.relative_to(ROOT)
        destination = overlay / relative
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(input_path, destination)
    locator = overlay / TOOLS_ROOT
    locator.parent.mkdir(parents=True, exist_ok=True)
    locator.symlink_to((ROOT / TOOLS_ROOT).readlink(), target_is_directory=True)
    stage_docs_test_tools(overlay, ROOT)
    git_entry = ROOT / ".git"
    if git_entry.is_file():
        shutil.copy2(git_entry, overlay / ".git")
    elif git_entry.is_dir():
        (overlay / ".git").symlink_to(git_entry, target_is_directory=True)
    return overlay
