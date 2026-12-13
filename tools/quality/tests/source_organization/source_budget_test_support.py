"""Small shared fixtures for source-budget and exception behavior tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from kamerton_quality import gate_registry
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.source_audit.source_audit_cpp import CONTROL_PATHS
from kamerton_quality.source_ownership.source_ownership_roots import (
    CPP_PRODUCTION_ROOTS,
    CPP_TEST_ROOTS,
)

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)

BUDGETS = SourceBudgets(450, 80, 300, 10)


def git_comparison_base(root: Path) -> str:
    """Commit a test-owned source fixture so comparison scope is an actual Git base."""
    for arguments in (
        ("init", "-q"),
        ("add", "."),
        (
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "fixture comparison base",
        ),
    ):
        subprocess.run(
            (str(fixture_executable()), "--no-optional-locks", "-C", str(root), *arguments),
            check=True,
            capture_output=True,
            timeout=30,
        )
        if arguments[0] == "init":
            stage_fixture_git(root)
    return subprocess.check_output(
        (str(fixture_executable()), "--no-optional-locks", "-C", str(root), "rev-parse", "HEAD"),
        text=True,
        timeout=30,
    ).strip()


CPP_CONFIG = """Checks: >
  -*,
  readability-*
WarningsAsErrors: '*'
CheckOptions:
  readability-function-size.BranchThreshold: '10'
"""


def component(name: str, language: str) -> QualityComponent:
    path = {
        "python": "tools/quality",
        "cpp": f"src/cpp/{name.removeprefix('cpp_')}",
        "csharp": "src/dotnet",
        "julia": "src/julia/Kamerton",
        "rust": "src/rust",
        "mojo": "src/mojo",
    }[language]
    return QualityComponent(
        name, "interpreted" if language == "python" else "compiled", Path(path), {}, BUDGETS
    )


def marker(rules: str, prefix: str = "#") -> str:
    return (
        f"{prefix} source-exception: rules={rules}; "
        "reason=explicit interoperability contract; owner=quality-team"
    )


def quality_document() -> dict[str, object]:
    return {
        "complexity_semantics": dict(gate_registry.COMPLEXITY_SEMANTICS),
        "components": [
            {
                "component_id": "quality_tools",
                "kind": "interpreted",
                "path": ".",
                "gates": {
                    **{
                        gate: [["python", "-V"]] for gate in ("format", "lint", "test", "typecheck")
                    },
                    "duplication": [list(gate_registry.DUPLICATION_COMMAND)],
                },
                "source_budgets": asdict(BUDGETS),
            }
        ],
        "required_compiled_gates": ["build", "duplication", "format", "lint", "test", "typecheck"],
        "required_interpreted_gates": ["duplication", "format", "lint", "test", "typecheck"],
    }


def prepare_integrity_source_fixture(root: Path, components: Sequence[QualityComponent]) -> None:
    """Supply real C++ audit/configuration inputs and the existing pinned Ruff test host."""
    source = Path(__file__).resolve().parents[4]
    for relative in (*CPP_PRODUCTION_ROOTS, *CPP_TEST_ROOTS):
        (root / relative).mkdir(parents=True, exist_ok=True)
    for selected in components:
        (root / selected.path).mkdir(parents=True, exist_ok=True)
    for relative in (
        "pyproject.toml",
        "src/cpp/.clang-tidy",
        "src/cpp/configuration/cmake/rocm_toolchain.cmake",
        "src/cpp/hip/CMakeLists.txt",
        "src/cpp/kokkos/CMakeLists.txt",
        "tools/test-harness/probes/hardware_limits/cmake/strict_gates.cmake",
        *CONTROL_PATHS,
    ):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, root / relative)
    (root / "src/cpp/hip/source/fixture.cpp").write_text(
        "int readable(int value_name) {\n    return value_name;\n}\n", encoding="utf-8"
    )
    (root / ".venv/bin").mkdir(parents=True)
    (root / ".venv/bin/ruff").symlink_to(Path(sys.executable).with_name("ruff"))


def write_owner_registry(
    path: Path, entries: list[dict[str, str]], *, materialize_sources: bool = True
) -> None:
    """Write fixture data; validate all optional source destinations before any writes."""
    root = path.parent.parent.resolve(strict=True)
    if (
        path.is_symlink()
        or not path.resolve().is_relative_to(root)
        or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1))
    ):
        raise ValueError("owner registry must remain a regular file inside its fixture root")
    sources: list[Path] = []
    if materialize_sources:
        for entry in entries:
            relative = entry["path"]
            candidate = PurePosixPath(relative)
            if (
                not relative
                or "\\" in relative
                or "\0" in relative
                or candidate.is_absolute()
                or candidate.as_posix() != relative
                or not candidate.parts
                or ".." in candidate.parts
            ):
                raise ValueError("owner source path must be canonical and inside its fixture root")
            suffix = (
                ".rs"
                if relative.startswith("src/rust/")
                else ".cpp"
                if relative.startswith("src/cpp/")
                else ".cs"
                if relative.startswith("src/dotnet/")
                else ".py"
            )
            source = root / relative / ("fixture" + suffix)
            if source.resolve() != source or (
                source.exists() and (not source.is_file() or source.stat().st_nlink != 1)
            ):
                raise ValueError("owner source must be a regular file inside its fixture root")
            sources.append(source)
    for source in sources:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(
            "value_name = 1\n" if source.suffix == ".py" else "// source ownership fixture\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"entries": entries, "ownership_model": "longest_prefix", "revision": 1}),
        encoding="utf-8",
    )
