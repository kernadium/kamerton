"""One real tiny CMake/compiler input fixture, shared by C++ and route-custody controls."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import cast

from benchmark_support import run_git
from kamerton_quality.coverage_cpp import coverage_cpp_environment
from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    resolve_executable_host,
    staged_test_executable,
)
from kamerton_quality.gate_registry import RegistryError
from kamerton_smoke.cpp_receipt_inputs import decode_receipt
from kamerton_smoke.cpp_source_inputs import RECEIPT_NAME, write_compiler_metadata
from kamerton_smoke.process import StagedExecutableError

_REPOSITORY = Path(__file__).resolve().parents[4]
BUILD = Path("build/cpp-hip/gate-device-release")
HEADER = "src/cpp/hip/dependency.hpp"
SOURCE = "src/cpp/hip/input.cpp"
CONFIGURED = (
    "spec/assets/consumed-versions.json",
    "spec/cpp-package-layout.json",
    "spec/quality-gates.json",
    "src/cpp/hip/CMakeLists.txt",
)


def _staged_host_tool(name: str) -> Path:
    """Resolve one host executable from PATH or the staged host-tool directory; fail closed."""
    discovered = shutil.which(name)
    if discovered is not None:
        return Path(discovered).resolve(strict=True)
    try:
        git_host = staged_test_executable(_REPOSITORY, "git")
        if name == "git":
            return git_host
        return resolve_executable_host(name, {"PATH": str(git_host.parent)})
    except (RegistryError, StagedExecutableError, OSError) as error:
        raise AssertionError(f"required host tool {name!r} is unavailable") from error


def rocm_clangxx() -> Path:
    """Resolve the ROCm HIP clang++ compiler from ROCM_PATH (or the standard ROCm root)."""
    configured = os.environ.get("ROCM_PATH")
    if configured is not None:
        rocm_root = Path(configured)
        if not configured or not rocm_root.is_absolute():
            raise AssertionError(
                f"ROCM_PATH must name an existing absolute directory: {configured!r}"
            )
    else:
        rocm_root = coverage_cpp_environment.CPP_ROCM_LINK
    compiler = rocm_root / "lib/llvm/bin/clang++"
    if not compiler.is_file():
        raise AssertionError(f"ROCm HIP compiler is unavailable at {compiler}")
    return compiler


def resolve_cpp_compiler() -> Path:
    """Resolve a real clang++ compiler via PATH, staged host tools, or ROCM_PATH; fail closed."""
    discovered = shutil.which("clang++")
    if discovered is not None:
        return Path(discovered).resolve(strict=True)
    with suppress(RegistryError, StagedExecutableError, OSError):
        git_host = staged_test_executable(_REPOSITORY, "git")
        staged = git_host.parent / "clang++"
        if staged.is_file():
            return staged.resolve(strict=True)
    return rocm_clangxx().resolve(strict=True)


def configure_environment(environment: Mapping[str, str] | None = None) -> dict[str, str]:
    """Preserve caller env/PATH order while appending staged cmake/ninja under closed PATH."""
    base = os.environ if environment is None else environment
    existing = base.get("PATH", "")
    directories = [entry for entry in existing.split(os.pathsep) if entry]
    changed = False
    for tool in ("cmake", "ninja"):
        if shutil.which(tool, path=existing) is None:
            directory = str(_staged_host_tool(tool).parent)
            if directory not in directories:
                directories.append(directory)
                changed = True
    if not changed:
        return dict(base)
    return {**base, "PATH": os.pathsep.join(directories)}


def receipt(root: Path) -> dict[str, object]:
    return decode_receipt(
        cast(dict[str, object], json.loads((root / BUILD / RECEIPT_NAME).read_bytes()))
    )


def configure_native(root: Path) -> None:
    registry = json.loads((root / "spec/quality-gates.json").read_bytes())
    component = next(row for row in registry["components"] if row["component_id"] == "cpp_hip")
    subprocess.run(
        component["gates"]["build"][0],
        cwd=root,
        env=configure_environment(),
        check=True,
        capture_output=True,
    )


def write_native_metadata(root: Path) -> None:
    write_compiler_metadata(
        root, root / BUILD, "cpp_hip", root / BUILD / "producer-input-paths.txt"
    )


def prepare_native_repository(root: Path) -> Path:
    """The caller supplies an initialized Git fixture, never a hand-built source proof."""
    compiler = str(resolve_cpp_compiler())
    (root / "src/cpp/hip").mkdir(parents=True, exist_ok=True)
    (root / HEADER).write_text("#pragma once\ninline constexpr int answer = 42;\n")
    (root / SOURCE).write_text('#include "dependency.hpp"\nint observed() { return answer; }\n')
    (root / "src/cpp/hip/unused.hpp").write_text("#error not a compiler input\n")
    metadata = (
        Path(__file__).resolve().parents[4] / "src/cpp/configuration/cmake/producer_metadata.cmake"
    )
    (root / "src/cpp/hip/CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(Control LANGUAGES CXX)\n"
        "set(CMAKE_EXPORT_COMPILE_COMMANDS ON)\nadd_library(control STATIC input.cpp)\n"
        f'include("{metadata}")\n'
        'kamerton_cpp_cache_inputs("${CMAKE_BINARY_DIR}/compiler-cache-inputs.txt")\n'
        'execute_process(COMMAND "${CMAKE_COMMAND}" -E env '
        f'"PYTHONPATH={Path(__file__).resolve().parents[2] / "src"}" "{sys.executable}" '
        '-B -m kamerton_smoke.cpp_configure_inputs "${CMAKE_CURRENT_SOURCE_DIR}/../../.." '
        '"${CMAKE_BINARY_DIR}" "${CMAKE_SOURCE_DIR}" '
        'CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" "${CMAKE_CXX_FLAGS_INIT}" '
        'CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}" "${CMAKE_CXX_FLAGS_RELEASE_INIT}" '
        "COMMAND_ERROR_IS_FATAL ANY)\n"
        'file(SHA256 "${CMAKE_BINARY_DIR}/compiler-configure-inputs.json" configure_digest)\n'
        'set(configure_marker "${CMAKE_BINARY_DIR}/compiler-configure-${configure_digest}.cmake")\n'
        'file(WRITE "${configure_marker}" "# exact configure custody ${configure_digest}\\n")\n'
        'include("${configure_marker}")\n'
    )
    (root / ".gitignore").write_text("build/\n")
    (root / "spec/assets").mkdir(parents=True, exist_ok=True)
    versions = {
        "spec_versions": {"graph": "graph_v1"},
        "file_format_versions": {"tensorpack": "tensorpack_v1"},
        "protocol_versions": {"request": "request_v1"},
    }
    (root / CONFIGURED[0]).write_text(json.dumps(versions, sort_keys=True, separators=(",", ":")))
    declaration = {
        "compiler_inputs": (BUILD / RECEIPT_NAME).as_posix(),
        "versions_path": CONFIGURED[0],
        "version_keys": {category: list(values) for category, values in versions.items()},
    }
    (root / CONFIGURED[1]).write_text(json.dumps({"consumed_inputs": {"cpp_hip": declaration}}))
    command = [
        "cmake",
        "--fresh",
        "-S",
        "src/cpp/hip",
        "-B",
        str(BUILD),
        "-G",
        "Ninja",
        f"-DCMAKE_CXX_COMPILER={compiler}",
    ]
    (root / CONFIGURED[2]).write_text(
        json.dumps(
            {
                "components": [
                    {
                        "component_id": "cpp_hip",
                        "path": "src/cpp/hip",
                        "gates": {"build": [command]},
                    }
                ]
            }
        )
    )
    run_git(root, "add", ".")
    run_git(root, "commit", "-m", "native compiler fixture")
    configure_native(root)
    (root / BUILD / "producer-input-paths.txt").write_text(
        "\n".join((*CONFIGURED, HEADER, SOURCE, "src/cpp/hip/unused.hpp")) + "\n"
    )
    write_native_metadata(root)
    return root
