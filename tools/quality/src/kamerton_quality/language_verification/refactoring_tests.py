"""Build-owned development test selection for suspended coverage machinery."""

from __future__ import annotations

from pathlib import Path

import pytest

from . import refactoring


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    del config
    root = Path.cwd()
    if refactoring.load(root).enabled("shared_python_tooling"):
        return None
    try:
        relative = collection_path.relative_to(root).as_posix()
    except ValueError:
        return None
    if refactoring.suspended_tool_path(relative):
        return True
    return None


def pytest_report_header(config: pytest.Config) -> str:
    del config
    return "development coverage tool checks suspended by committed registry; no coverage PASS"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    root = Path.cwd()
    if refactoring.load(root).enabled("shared_python_tooling"):
        return
    kept: list[pytest.Item] = []
    suspended: list[pytest.Item] = []
    for item in items:
        relative = item.path.relative_to(root).as_posix()
        target = suspended if refactoring.suspended_tool_test(relative, item.name) else kept
        target.append(item)
    items[:] = kept
    config.hook.pytest_deselected(items=suspended)
