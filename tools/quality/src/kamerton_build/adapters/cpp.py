"""CMake/CTest own native builds; prerequisite SDKs are inspected, not fabricated."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..registry import BuildError, Registry
from ..rocm_environment import DEFAULT_ROCM_ROOT, select_rocm_root

DEFAULT_ROCM_CLANG_TIDY = (DEFAULT_ROCM_ROOT / "lib/llvm/bin/clang-tidy").as_posix()


def rocm_root(environment: Mapping[str, str]) -> Path:
    """Select an ordinary-build SDK location; coverage authenticates its own root separately."""
    return select_rocm_root(environment, error_type=BuildError)


def tool_path(tool: str, environment: Mapping[str, str]) -> str:
    """Relocate only the existing SDK-relative native doctor tool roles, not arbitrary commands."""
    path = Path(tool)
    if not path.is_relative_to(DEFAULT_ROCM_ROOT) or not any(
        key.casefold() == "rocm_path" for key in environment
    ):
        return tool
    root = rocm_root(environment)
    selected = root / path.relative_to(DEFAULT_ROCM_ROOT)
    if selected.exists() and not selected.resolve(strict=True).is_relative_to(root):
        raise BuildError("The selected SDK tool escapes ROCM_PATH.")
    return str(selected)


def setup_commands(row: dict[str, Any], registry: Registry) -> list[list[str]]:
    del row, registry
    return []


def validate(command: list[str], required_version: str) -> None:
    del required_version
    if command[0] not in {"cmake", "ctest", ".venv/bin/python"}:
        raise ValueError("C++ checks require CMake, CTest or the registered Python checker host.")


def require_environment(environment: Mapping[str, str]) -> None:
    importlib.import_module(
        "kamerton_quality.coverage_cpp.coverage_cpp_environment"
    ).reject_caller_overrides(environment)
    if any(key.casefold() == "rocm_path" for key in environment):
        rocm_root(environment)


def telemetry(environment: Mapping[str, str]) -> dict[str, str]:
    return {
        "setting": "compiler_or_SDK_telemetry_unknown",
        "caller_ctest_submit_url": "set" if "CTEST_SUBMIT_URL" in environment else "unset",
    }


__all__ = [
    "DEFAULT_ROCM_CLANG_TIDY",
    "DEFAULT_ROCM_ROOT",
    "require_environment",
    "rocm_root",
    "setup_commands",
    "telemetry",
    "tool_path",
    "validate",
]
