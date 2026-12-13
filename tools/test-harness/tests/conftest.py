"""Count the one coverage-owned real train case in the registered full-root collection."""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import os
import shutil
import sys
from collections.abc import Callable, Generator
from pathlib import Path
from typing import cast

import pytest

_LINUX_PR_SET_CHILD_SUBREAPER = 36
_LINUX_PR_GET_CHILD_SUBREAPER = 37

_REQUIRED_NAME = (
    "test_should_replay_functional_transactions_when_real_educational_untimed_smoke_runs"
)
_REQUIRED_FILE = "test_benchmark_ordinary_train.py"
_ORDINARY_SELECTION = "not coverage_bound_dotnet_educational_train"
_PASSED_PHASES = pytest.StashKey[set[str]]()
_ENFORCED = pytest.StashKey[bool]()
_OMITTED = pytest.StashKey[list[tuple[str, str]]]()
_PHASES = frozenset({"setup", "call", "teardown"})
_SOURCE_TRANSPORT_VARIABLES = (
    "KAMERTON_SOURCE_COMMIT",
    "KAMERTON_SOURCE_TREE",
    "KAMERTON_SOURCE_BINDING_REFERENCE",
)


@pytest.fixture(scope="session", autouse=True)
def source_transport_session() -> Generator[None]:
    """Isolate session fixtures before any synthetic repository is captured."""
    with pytest.MonkeyPatch.context() as patch:
        for name in _SOURCE_TRANSPORT_VARIABLES:
            patch.delenv(name, raising=False)
        yield


@pytest.fixture(autouse=True)
def source_transport_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Caller claims are not a test's input; deliberate in-test claims remain testable."""
    for name in _SOURCE_TRANSPORT_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def _subreaper_enabled() -> bool:
    if sys.platform != "linux":
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    flag = ctypes.c_int(0)
    if libc.prctl(_LINUX_PR_GET_CHILD_SUBREAPER, ctypes.byref(flag)) != 0:
        return False
    return flag.value != 0


def _reap_exited_children() -> None:
    while True:
        try:
            reaped_pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if reaped_pid == 0:
            return


@contextlib.contextmanager
def isolated_subreaper() -> Generator[None]:
    """Restore process-global Linux subreaper state if the enclosed block enables it."""
    was_enabled = _subreaper_enabled()
    try:
        yield
    finally:
        if not was_enabled and _subreaper_enabled():
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(_LINUX_PR_SET_CHILD_SUBREAPER, 0) != 0:
                raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER, 0) failed")
            _reap_exited_children()


@pytest.fixture(autouse=True)
def subreaper_test_isolation() -> Generator[None]:
    """Keep process-global Linux subreaper state from leaking across tests in a worker."""
    with isolated_subreaper():
        yield


@pytest.fixture(scope="session")
def native_graph_fixture_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Keep strict qualification inputs separate from shared, hard-linked CAS fixtures."""
    # Loaded here, not when this file is imported: the canonical reference is optional for the
    # harness, and the fake full-root collections copy this file into folders without it.
    placement = importlib.import_module("kamerton_canonical.runner.current_answers.placement")
    answer_directory = cast(Callable[[Path, str], Path], placement.answer_directory)
    source = answer_directory(Path(__file__).resolve().parents[3], "docs/evidence/goldens/v1")
    destination = tmp_path_factory.mktemp("native-graph") / "fixtures"
    # Copy once per session; preserve symlinks so custody checks still refuse them.
    return Path(shutil.copytree(source, destination, symlinks=True, copy_function=shutil.copyfile))


def _is_required_nodeid(nodeid: str) -> bool:
    suffix = f"{_REQUIRED_FILE}::{_REQUIRED_NAME}"
    return nodeid == suffix or nodeid.endswith("/" + suffix)


def pytest_collection_finish(session: pytest.Session) -> None:
    full_root = any(
        Path(argument).resolve() == Path(__file__).parent for argument in session.config.args
    )
    enforce = full_root and session.config.option.markexpr != _ORDINARY_SELECTION
    session.stash[_ENFORCED] = enforce and not session.config.option.collectonly
    session.stash[_PASSED_PHASES] = set()
    if full_root and not enforce:
        omitted = session.stash.get(_OMITTED, [])
        if omitted != [(_REQUIRED_FILE, _REQUIRED_NAME)]:
            raise pytest.UsageError(
                "ordinary selection must omit exactly the named real dotnet_educational train case"
            )
    if enforce:
        required = [item for item in session.items if _required(item)]
        marked = [
            item
            for item in session.items
            if item.get_closest_marker("coverage_bound_dotnet_educational_train")
        ]
        if len(required) != 1 or marked != required:
            raise pytest.UsageError(
                "coverage collection must contain exactly the named real educational train case"
            )


def pytest_deselected(items: list[pytest.Item]) -> None:
    for item in items:
        if item.get_closest_marker("coverage_bound_dotnet_educational_train"):
            omitted = item.session.stash.get(_OMITTED, [])
            item.session.stash[_OMITTED] = [*omitted, (item.path.name, item.name)]


def _required(item: pytest.Item) -> bool:
    return item.path.name == _REQUIRED_FILE and item.name == _REQUIRED_NAME


_RECORDED_PHASES: set[str] = set()


def pytest_configure(config: pytest.Config) -> None:
    del config
    _RECORDED_PHASES.clear()


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if _is_required_nodeid(report.nodeid) and report.passed:
        _RECORDED_PHASES.add(report.when)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    del exitstatus
    if hasattr(session.config, "workerinput"):
        return
    if session.stash.get(_ENFORCED, False) and _RECORDED_PHASES != _PHASES:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                "required coverage dotnet_educational train case did not pass every phase", red=True
            )
