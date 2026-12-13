"""Opt-in SDK import refusal for host-only tests and a fresh route selection for every test."""

import ast
import builtins
import importlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from kamerton_iree._internal.iree_hal_api import staging_read_runtime_api
from kamerton_iree._internal.iree_runtime_api import (
    kernel_runtime_api,
    metadata_runtime_api,
    runtime_api,
)
from kamerton_iree.kernels import execution_target
from kamerton_iree.kernels.runtime_identity import HIP_TARGET_SETTING, hip_target_architecture

# A simulated HIP compile target for host tests, so their compiler arguments do not depend on the
# machine; physical (rocm) tests detect the GPU that is actually present.
SIMULATED_HIP_TARGET = "gfx1151"


@contextmanager
def _refuse_sdk_imports() -> Iterator[None]:
    """Refuse actual SDK import attempts without deleting previously loaded modules."""

    original_import = builtins.__import__
    original_import_module = importlib.import_module

    def require_host_import(name: str) -> None:
        if name == "iree" or name.startswith("iree."):
            raise AssertionError(f"host-only operation attempted SDK import: {name}")

    def guarded_import(
        name: str,
        global_namespace: dict[str, Any] | None = None,
        local_namespace: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        if level == 0:
            require_host_import(name)
        return original_import(name, global_namespace, local_namespace, fromlist, level)

    def guarded_import_module(name: str, package: str | None = None) -> ModuleType:
        if not name.startswith("."):
            require_host_import(name)
        return original_import_module(name, package)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(builtins, "__import__", guarded_import)
        monkeypatch.setattr(importlib, "import_module", guarded_import_module)
        yield


@pytest.fixture
def refuse_iree_sdk_imports() -> Iterator[None]:
    """Apply the same opt-in import boundary while a host-only test executes."""

    with _refuse_sdk_imports():
        yield


def _uses_host_import_guard(module_path: Path) -> bool:
    """Recognize this suite's existing literal module-level usefixtures declaration."""

    for statement in ast.parse(module_path.read_text(encoding="utf-8")).body:
        if not isinstance(statement, ast.Assign) or not any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in statement.targets
        ):
            continue
        for node in ast.walk(statement.value):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "usefixtures"
                and any(
                    isinstance(argument, ast.Constant)
                    and argument.value == "refuse_iree_sdk_imports"
                    for argument in node.args
                )
            ):
                return True
    return False


class _HostOnlyModule(pytest.Module):
    def _getobj(self) -> ModuleType:
        with _refuse_sdk_imports():
            load_module: Callable[[], ModuleType] = super()._getobj
            return load_module()


def pytest_pycollect_makemodule(
    module_path: Path, parent: pytest.Collector
) -> pytest.Module | None:
    """Guard opted-in modules before their top-level code executes, not after collection."""

    if _uses_host_import_guard(module_path):
        return _HostOnlyModule.from_parent(parent, path=module_path)
    return None


@pytest.fixture(autouse=True)
def unselected_execution_route() -> Iterator[None]:
    """Start and end each test with no route selected, as a fresh one-request process does.

    Engine operations select the route their configuration names; clearing the selection keeps
    one test's route from refusing the next test's. The target module imports no IREE SDK.
    """

    execution_target._SELECTION.current = None
    yield
    execution_target._SELECTION.current = None


@pytest.fixture(autouse=True)
def fresh_runtime_admission() -> Iterator[None]:
    """Admit the IREE runtime afresh in every test, as a new one-request process does.

    The admission is cached per process, so a test that changes the selected version or the
    vendor exports would otherwise see an earlier test's admission.
    """

    admissions = (runtime_api, kernel_runtime_api, metadata_runtime_api, staging_read_runtime_api)
    for admission in admissions:
        admission.cache_clear()
    yield
    for admission in admissions:
        admission.cache_clear()


@pytest.fixture(autouse=True)
def hip_target_for_the_test(request: pytest.FixtureRequest) -> Iterator[None]:
    """Host tests compile for SIMULATED_HIP_TARGET; physical tests read the present GPU.

    The detection is cached per process, so the cache is cleared around every test.
    """

    hip_target_architecture.cache_clear()
    with pytest.MonkeyPatch.context() as monkeypatch:
        if request.node.get_closest_marker("rocm") is None:
            monkeypatch.setenv(HIP_TARGET_SETTING, SIMULATED_HIP_TARGET)
        yield
    hip_target_architecture.cache_clear()
