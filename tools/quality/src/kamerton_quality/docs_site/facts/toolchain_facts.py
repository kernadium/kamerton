"""Toolchain versions read from the files that pin them; a missing pin stops the build."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from kamerton_build.adapters.cpp import DEFAULT_ROCM_CLANG_TIDY
from kamerton_build.version_predicates import effective_tool_versions

# (fact name, pinning file, pattern whose first group is the version)
_PINS: tuple[tuple[str, str, str], ...] = (
    ("dotnet_sdk", "global.json", r'"version"\s*:\s*"([^"]+)"'),
    ("rust", "src/rust/rust-toolchain.toml", r'^channel\s*=\s*"([^"]+)"'),
    ("julia", "src/julia/Kamerton/Project.toml", r'^julia\s*=\s*"=([^"]+)"'),
    ("reactant", "src/julia/Kamerton/Project.toml", r'^Reactant\s*=\s*"=([^"]+)"'),
    ("python", ".python-version", r"^(\d+\.\d+)\s*$"),
    ("mojo", "src/mojo/Makefile", r"^EXPECTED_MOJO_VERSION\s*:=\s*Mojo\s+(\S+)"),
    ("mojo_build", "src/mojo/Makefile", r"^EXPECTED_MOJO_VERSION\s*:=\s*Mojo\s+\S+\s+\((\w+)\)"),
    ("max", "src/mojo/Makefile", r"^EXPECTED_MAX_VERSION\s*:=\s*(\S+)"),
    (
        "cmake_minimum",
        "src/cpp/hip/CMakeLists.txt",
        r"cmake_minimum_required\(VERSION\s+([\d.]+)\)",
    ),
    (
        "kokkos",
        "src/cpp/kokkos/CMakeLists.txt",
        r"(?:kamerton_find_kokkos_package|find_package)\(Kokkos\s+([\d.]+)\b",
    ),
    (
        "kokkos_kernels",
        "src/cpp/kokkos/CMakeLists.txt",
        r"(?:kamerton_find_kokkos_package|find_package)\(\s*KokkosKernels\s+([\d.]+)\b",
    ),
    ("jax", "requirements/python_jax-rocm-runtime.lock.txt", r"^jax==([\w.]+)"),
    ("iree", "requirements/python_iree-runtime.lock.txt", r"iree_base_compiler-([\d.]+)-"),
    ("pytorch", "requirements/python_triton-rocm-runtime.lock.txt", r"^torch==([\d.]+)\+rocm"),
    ("rocm", "requirements/python_triton-rocm-runtime.lock.txt", r"^torch==[\d.]+\+rocm([\d.]+)"),
    ("triton", "requirements/python_triton-rocm-runtime.lock.txt", r"^triton==([\d.]+)\+"),
)
# (fact name, Julia Manifest.toml path, package table under [deps])
_MANIFEST_PACKAGES: tuple[tuple[str, str, str], ...] = (
    ("reactant_jll", "src/julia/Kamerton/environments/reactant/Manifest.toml", "Reactant_jll"),
)
_GATE_TOOLS: tuple[tuple[str, str, str, str | None], ...] = (
    ("node", "rust", "node", None),
    ("chromium", "rust", "chromium-browser", None),
    ("clang_tidy_host", "cpp", "clang-tidy", None),
    ("clang_tidy_rocm", "cpp", DEFAULT_ROCM_CLANG_TIDY, None),
    ("mojo_cc", "mojo", "cc", None),
    ("mojo_cc_cpu", "mojo", "cc", "cpu"),
)
QUALITY_GATES = "spec/quality-gates.json"


def toolchain_input_paths(root: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            {root / relative for _, relative, _ in _PINS}
            | {root / relative for _, relative, _ in _MANIFEST_PACKAGES}
            | {root / QUALITY_GATES}
        )
    )


def _manifest_versions(root: Path) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name, relative, package in _MANIFEST_PACKAGES:
        try:
            document = tomllib.loads((root / relative).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"{relative} is not valid TOML") from error
        deps = document.get("deps")
        entries = deps.get(package) if isinstance(deps, dict) else None
        if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
            raise ValueError(f"{relative} must pin exactly one {package} entry")
        version = entries[0].get("version")
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"{relative} pins no {package} version the docs show")
        versions[name] = version
    return versions


def _gate_versions(root: Path) -> dict[str, str]:
    families = json.loads((root / QUALITY_GATES).read_bytes())["frontdoor"]["families"]
    versions: dict[str, str] = {}
    for name, family, tool, route in _GATE_TOOLS:
        effective = effective_tool_versions(families.get(family, {}), route)
        value = effective.requirements.get(tool)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{QUALITY_GATES} pins no {tool} version for the {family} family")
        versions[name] = value
    return versions


def toolchain_facts(root: Path) -> dict[str, str]:
    """Every pinned toolchain version, by name, from its own pinning file."""
    versions: dict[str, str] = {}
    for name, relative, pattern in _PINS:
        match = re.search(pattern, (root / relative).read_text(encoding="utf-8"), re.MULTILINE)
        if match is None:
            raise ValueError(f"{relative} does not pin the {name} version the docs show")
        versions[name] = match.group(1)
    return {**versions, **_manifest_versions(root), **_gate_versions(root)}
