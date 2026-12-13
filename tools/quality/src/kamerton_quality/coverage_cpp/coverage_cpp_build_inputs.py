"""Portable C++ configure-input identities, including the registered diagnostic unit."""

from __future__ import annotations

import os
from pathlib import Path

from ..source_ownership.source_ownership_roots import HARDWARE_LIMITS_ROOT, hardware_limits_selected

CPP_BUILD_INPUT_NAMES = frozenset(
    {".clang-format", ".clang-tidy", "CMakeLists.txt", "CMakePresets.json"}
)
CPP_BUILD_INPUT_SUFFIXES = frozenset({".cmake", ".in"})


def build_input_paths(repository_root: Path) -> tuple[str, ...]:
    """Bind existing C++ inputs and, when selected, all diagnostic CMake inputs."""
    families = [repository_root / "src/cpp"]
    if hardware_limits_selected(repository_root):
        families.append(repository_root / HARDWARE_LIMITS_ROOT)
    paths = [
        (Path(directory) / name).relative_to(repository_root).as_posix()
        for family in families
        for directory, _directories, names in os.walk(family)
        for name in names
        if name in CPP_BUILD_INPUT_NAMES or Path(name).suffix in CPP_BUILD_INPUT_SUFFIXES
    ]
    return tuple(sorted(paths))
