"""Explicit unit-test dependency isolation, never execution/reuse authentication."""

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import coverage_environment
from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    selected_test_executable,
    staged_test_executable,
)
from kamerton_quality.coverage_rust import coverage_rust_environment


@pytest.fixture(
    params=[
        pytest.param(".cpp", id="cpp-source"),
        pytest.param(".cc", id="cc-source"),
        pytest.param(".cxx", id="cxx-source"),
        pytest.param(".c", id="c-source"),
        pytest.param(".hip", id="hip-source"),
        pytest.param(".hpp", id="hpp-header"),
        pytest.param(".h", id="h-header"),
        pytest.param(".hh", id="hh-header"),
        pytest.param(".hxx", id="hxx-header"),
    ]
)
def cpp_suffix(request: pytest.FixtureRequest) -> str:
    """One literal-ID case table for all nine C/C++/HIP source and header suffixes."""
    return cast(str, request.param)


@pytest.fixture(
    params=[
        pytest.param(".cc", id="cc"),
        pytest.param(".cxx", id="cxx"),
        pytest.param(".c", id="c"),
        pytest.param(".h", id="h"),
        pytest.param(".hh", id="hh"),
        pytest.param(".hxx", id="hxx"),
    ]
)
def adjacent_cpp_suffix(request: pytest.FixtureRequest) -> str:
    """One literal-ID case table for the adjacent C/C++ source-enumeration controls."""
    return cast(str, request.param)


@pytest.fixture(autouse=True)
def gpu_authority_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No test inherits host GPU authority, lane locks, or the 16 GiB production memory reserve.

    A full check run under the authority or an exclusive lane lock would otherwise have every
    nested front door refuse or deadlock on the lock its own parent holds, and containers with
    under 16 GiB free headroom would stall tiny synthetic front-door tests on MemoryGate. Tests
    that exercise those controls configure the variables themselves.
    """
    for name in ("KAMERTON_GPU_AUTHORITY", "KAMERTON_GPU_AUTHORITY_LOG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAMERTON_LANES_LOCK", str(tmp_path / "test.lanes"))
    monkeypatch.setenv("KAMERTON_MEMORY_RESERVE_MIB", "1")


@pytest.fixture
def prepared_git_lookup(monkeypatch: pytest.MonkeyPatch) -> Path:
    """Nested runner setup uses the genuinely staged Git, not the outer child's empty PATH."""
    source = Path(__file__).resolve().parents[3]
    git = Path(selected_test_executable(source, "git")).resolve(strict=True)
    resolve = coverage_environment.resolve_executable_host
    monkeypatch.setattr(
        coverage_environment,
        "resolve_executable_host",
        lambda name, environment: git if name == "git" else resolve(name, environment),
    )
    return git


@pytest.fixture
def staged_fixture_git(tmp_path: Path) -> None:
    """Give a simulated build root the real Git locator used by a sealed collection."""
    source = Path(__file__).resolve().parents[3]
    git = Path(selected_test_executable(source, "git")).resolve(strict=True)
    coverage_environment.stage_test_git_executable(tmp_path, {"PATH": str(git.parent)})


@pytest.fixture
def staged_test_tools(tmp_path: Path) -> Path:
    """Copy only the genuine local host locator for isolated native parser controls."""
    source = Path(__file__).resolve().parents[3]
    staged_test_executable(source, "julia")
    relative = "build/coverage/tmp/test-tools.json"
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((source / relative).read_bytes())
    return target


@pytest.fixture
def isolated_reuse_context(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Keep coverage-input/reconstruction logic real while isolating runtime collection."""
    context = {
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "runtime_sha256": "c" * 64,
        "execution_environment_sha256": "d" * 64,
        "local_environment_sha256": "e" * 64,
    }
    source_root = Path(__file__).resolve().parents[3]
    real_capture = coverage_observations.current_reuse_context

    def capture(root: Path) -> Mapping[str, object]:
        if root.resolve() == source_root:
            return dict(real_capture(root))
        return dict(context)

    monkeypatch.setattr(coverage_observations, "current_reuse_context", capture)
    return context


@pytest.fixture
def isolated_rust_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native-host fixtures isolate source capture, covered separately by real-Git controls."""
    monkeypatch.setattr(coverage_rust_environment, "load_parts_annex", lambda _root: {})
    monkeypatch.setattr(
        coverage_rust_environment,
        "source_environment",
        lambda _root, _runner: {
            "KAMERTON_SOURCE_COMMIT": "a" * 40,
            "KAMERTON_SOURCE_TREE": "b" * 40,
        },
    )
