"""Positive and negative controls for dependency integrity and source ownership."""

from __future__ import annotations

import errno
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

from kamerton_build import shared_tools

from .. import bootstrap
from ..coverage_execution.coverage_environment_hosts import selected_test_executable
from ..dependencies.dependency_inventory import (
    DependencyInventoryError,
    check_dependency_document,
    verify_dependency_inventory,
)
from ..gate_registry import load_engine_ids
from ..source_ownership.source_ownership import (
    SourceOwnershipError,
    load_source_ownership,
    owner_for_path,
)
from . import checker_dotnet_fixtures as _dotnet_fixtures
from .accounting_mutations import mutation_operation

seed_dotnet_coverage_input = _dotnet_fixtures.seed_dotnet_coverage_input
_stage_fixture_coverlet = _dotnet_fixtures._stage_fixture_coverlet

CONTROL_IDS: Mapping[str, str] = {
    "dependency_inventory": "DEPENDENCY_INVENTORY_CONTROL",
    "source_ownership": "SOURCE_OWNERSHIP_CONTROL",
}
FULL_MODE_ONLY_CONTROLS: frozenset[str] = frozenset()
MUTATION_IDS: Mapping[str, frozenset[str]] = {
    "dependency_inventory": frozenset(
        {
            "DEP003_PYLOCK_HEADER",
            "DEP007_ARTIFACT_DRIFT",
            "DEP008_FLOATING_ACTION",
            "DEP009_DOCUMENT_DRIFT",
            "DEP010_EVIDENCE_BYTES",
            "DEP010_EVIDENCE_DRIFT",
            "DEP010_EVIDENCE_ESCAPE",
            "DEP010_EVIDENCE_MISSING",
            "DEP010_EXTRA_DISTRIBUTION",
            "DEP010_RETAINED_EVIDENCE",
        }
    ),
    "source_ownership": frozenset({"OWN104_MISSING_ROOT", "OWN105_UNCLASSIFIED_SOURCE"}),
}
_EXPECTED_RULE = {
    mutation: mutation.split("_", 1)[0]
    for mutations in MUTATION_IDS.values()
    for mutation in mutations
}


def run_control(repository_root: Path, checker_id: str) -> str:
    """Run a real positive control, without private merge-stage admission."""
    root = repository_root.resolve()
    controls: Mapping[str, Callable[[], None]] = {
        "dependency_inventory": lambda: _dependency_control(root),
        "source_ownership": lambda: _source_control(root),
    }
    if checker_id not in controls:
        raise ValueError(f"unknown checker control: {checker_id}")
    controls[checker_id]()
    return CONTROL_IDS[checker_id]


def integrity_input_fields(
    root: Path, *, development: bool
) -> Mapping[str, str | bool | Mapping[str, str]]:
    """Record the actual Git source and interpreter, not a coverage-history approval."""
    git = selected_test_executable(root, "git")
    commit = subprocess.check_output([git, "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output([git, "status", "--porcelain"], cwd=root))
    return {
        "source_commit": commit,
        "source_dirty": dirty,
        "build": {"executable": sys.executable, "python": sys.version.split()[0]},
        "execution_scope": "development" if development else "full",
    }


def _dependency_control(root: Path) -> None:
    verify_dependency_inventory(root)
    check_dependency_document(root)


def _source_control(root: Path) -> None:
    engine_ids = load_engine_ids(root / "spec/engines.json")
    entries = load_source_ownership(root / "spec/source-ownership.json", engine_ids)
    for source_root in (
        "canonical-reference/src/kamerton_canonical",
        "tools/quality/src/kamerton_quality",
        "tools/test-harness/src/kamerton_benchmark",
        "tools/test-harness/src/kamerton_smoke",
    ):
        for path in (root / source_root).rglob("*.py"):
            owner_for_path(path.relative_to(root).as_posix(), entries)


def run_mutation(repository_root: Path, mutation_id: str, temporary_root: Path) -> str:
    """Run the independent negative in a disposable copy, preserving real integrity checks."""
    if mutation_id not in _EXPECTED_RULE:
        raise ValueError(f"unknown accounting mutation: {mutation_id}")
    root = temporary_root / "final"
    shutil.copytree(
        repository_root.resolve(),
        root,
        ignore=shutil.ignore_patterns(
            ".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv", "build", "__pycache__"
        ),
        copy_function=partial(
            _copy_fixture_file, golden_root=repository_root.resolve() / "docs/evidence/goldens"
        ),
    )
    _copy_dependency_evidence(repository_root, root)
    try:
        mutation_operation(root, mutation_id)()
    except (DependencyInventoryError, SourceOwnershipError) as error:
        return mutation_id if str(error).startswith(_EXPECTED_RULE[mutation_id]) else "WRONG_RULE"
    return "NOT_REJECTED"


def _copy_fixture_file(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    golden_root: Path,
) -> str:
    """The dependency/ownership mutations never write golden inputs."""
    source_path, destination_path = Path(source), Path(destination)
    if source_path.is_relative_to(golden_root):
        try:
            destination_path.hardlink_to(source_path)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            shutil.copy2(source_path, destination_path)
    else:
        shutil.copy2(source_path, destination_path)
    return os.fspath(destination_path)


def _copy_dependency_evidence(repository_root: Path, copied_root: Path) -> None:
    source = repository_root / ".venv/lib/python3.14/site-packages"
    destination = copied_root / ".venv/lib/python3.14/site-packages"
    destination.mkdir(parents=True)
    for distribution in source.glob("*.dist-info"):
        shutil.copytree(distribution, destination / distribution.name)
    engine_ids = load_engine_ids(repository_root / "spec/engines.json")
    for engine_id in ("python_jax", "python_iree"):
        if engine_id not in engine_ids:
            continue
        # The disposable copy reads the same authenticated shared install through its own locator.
        selected = bootstrap.require_engine_runtime(repository_root, engine_id)
        shared_tools.link(
            copied_root,
            f"build/quality/{engine_id}/runtime",
            selected.parent.parent.resolve(strict=True),
        )


__all__ = ["CONTROL_IDS", "MUTATION_IDS", "run_control", "run_mutation"]
