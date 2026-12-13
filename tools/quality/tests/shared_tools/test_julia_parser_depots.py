"""The stdlib-only Julia parsers read and write only the work folder's own depots."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_build import shared_tools
from kamerton_quality.architecture_edges import architecture_edges_julia
from kamerton_quality.architecture_edges.architecture_edges_model import ArchitectureEdgeError
from kamerton_quality.coverage_execution.coverage_environment_hosts import selected_test_executable
from kamerton_quality.duplication_rules import duplication_filters
from kamerton_quality.duplication_rules.duplication_reports import DuplicationError
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.source_audit import source_audit_julia
from kamerton_quality.test_contracts import julia_test_contract

from tools.quality.tests.shared_tools.shared_tools_support import (
    ROOT,
    install_fixture,
    julia_checkout,
    use_fixture_shared_root,
)

_SOURCE = "src/julia/Kamerton/fixture.jl"
_HELPER = "src/julia/Kamerton/source_audit.jl"
_PARSERS: dict[str, tuple[Callable[[Path, Path], object], type[Exception]]] = {
    "architecture": (
        lambda root, _path: architecture_edges_julia._parse_sources(root, (_SOURCE,)),
        ArchitectureEdgeError,
    ),
    "duplication": (
        lambda root, path: duplication_filters._julia_bounds(root, (path,)),
        DuplicationError,
    ),
    "source-audit": (lambda _root, path: source_audit_julia._parsed_spans((path,)), RegistryError),
    "test-contract": (lambda _root, path: julia_test_contract.parsed_tests((path,)), RegistryError),
}


def _checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A running checkout with the Julia lock files and one small Julia source file."""
    root = tmp_path / "work"
    julia_checkout(root)
    shutil.copyfile(ROOT / _HELPER, root / _HELPER)
    source = root / _SOURCE
    source.write_text('@testset "Should hold when fixed" begin\n    @test true\nend\n')
    _stage_running_hosts(root)
    monkeypatch.setattr(shared_tools, "CHECKOUT_ROOT", root)
    return root, source


def _stage_running_hosts(root: Path) -> None:
    """Stage the running checkout's own git and Julia for the work folder, as the build does.

    With PATH closed, as in the coverage run, the architecture parser finds Julia only through
    the staged locator of the tree it audits; the other parsers use the running checkout's.
    """
    locator = {"schema": "kamerton.coverage-test-tools/v1"}
    for name in ("git", "julia"):
        host = Path(selected_test_executable(ROOT, name)).resolve(strict=True)
        locator[f"{name}_executable"] = host.as_posix()
    receipt = root / "build/coverage/tmp/test-tools.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(locator))


def _recorded_launches(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each launched Julia child's depot path; the launch itself is real."""
    launches: list[str] = []
    real_run = subprocess.run

    def run(argv: Sequence[str], **options: object) -> subprocess.CompletedProcess[str]:
        launches.append(cast(Mapping[str, str], options["env"])["JULIA_DEPOT_PATH"])
        return cast("subprocess.CompletedProcess[str]", cast(Any, real_run)(argv, **options))

    monkeypatch.setattr(subprocess, "run", run)
    return launches


@pytest.mark.parametrize(
    "parser",
    (
        pytest.param("architecture", id="architecture"),
        pytest.param("duplication", id="duplication"),
        pytest.param("source-audit", id="source-audit"),
        pytest.param("test-contract", id="test-contract"),
    ),
)
def test_should_parse_silently_with_the_work_folder_depots_when_a_runner_named_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parser: str
) -> None:
    # Given: a runner-chosen depot in the caller's environment, a complete fixture shared depot
    # behind the running checkout's locator, and no work depot yet.
    root, source = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("JULIA_DEPOT_PATH", str(tmp_path / "runner-depot"))
    use_fixture_shared_root(monkeypatch, root)
    install = shared_tools.Install("julia-depot", shared_tools.julia_lock_inputs(root), {})
    install_fixture(root, shared_tools.JULIA_SHARED_DEPOT, install, {"packages/.keep": b""})
    launches = _recorded_launches(monkeypatch)
    parse, _error = _PARSERS[parser]
    # When: the real parser runs Julia on the file; it fails on any standard-error output.
    parse(root, source)
    # Then: Julia ran once with the fresh work depot first and the shared depot second, and
    # stayed silent; the runner's depot was never named.
    work = root / shared_tools.JULIA_WORK_DEPOT
    assert launches == [f"{work}:{install.folder()}"]
    assert work.is_dir()


@pytest.mark.parametrize(
    "parser",
    (
        pytest.param("architecture", id="architecture"),
        pytest.param("duplication", id="duplication"),
        pytest.param("source-audit", id="source-audit"),
        pytest.param("test-contract", id="test-contract"),
    ),
)
def test_should_refuse_before_launching_julia_when_no_shared_depot_is_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parser: str
) -> None:
    # Given: a running checkout without a shared depot locator and a runner-chosen depot.
    root, source = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("JULIA_DEPOT_PATH", str(tmp_path / "runner-depot"))
    launches = _recorded_launches(monkeypatch)
    parse, error = _PARSERS[parser]
    # When: the parser is asked to run.
    with pytest.raises(error):
        parse(root, source)
    # Then: Julia never started with the inherited depot.
    assert launches == []
