"""Existing exact ownership/denominator tables; no independent admission authority."""

from __future__ import annotations

import functools
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from kamerton_build.rocm_environment import DEFAULT_ROCM_ROOT
from kamerton_build.strict_json import StrictJsonError, load_unique_json
from kamerton_smoke import input_ownership

_CHECKOUT_ROOT = Path(__file__).resolve().parents[5]
_COV_DECISION_RELATIVE = Path("spec/decisions/COV-001.json")
_KOKKOS_CONFIGURE_COMMAND_ID = "cpp_kokkos_coverage_configure"
_KOKKOS_DIR_FLAG = "-DKokkos_DIR="
_KOKKOS_CMAKE_DEPTH = 3

CPP_SOURCE_SUFFIXES = frozenset({".cpp", ".cc", ".cxx", ".c", ".hip", ".hpp", ".h", ".hh", ".hxx"})
HARDWARE_LIMITS_COMPONENT_ID = input_ownership.HARDWARE_LIMITS_COMPONENT_ID
HARDWARE_LIMITS_ROOT = input_ownership.HARDWARE_LIMITS_ROOT
HARDWARE_LIMITS_PRODUCTION_SCOPES = (
    f"{HARDWARE_LIMITS_ROOT}/common/common.cpp",
    f"{HARDWARE_LIMITS_ROOT}/common/common.hpp",
    f"{HARDWARE_LIMITS_ROOT}/common/publication.cpp",
    f"{HARDWARE_LIMITS_ROOT}/common/publication.hpp",
    f"{HARDWARE_LIMITS_ROOT}/common/source_identity.cpp",
    f"{HARDWARE_LIMITS_ROOT}/common/source_identity.hpp",
    f"{HARDWARE_LIMITS_ROOT}/cpu/include",
    f"{HARDWARE_LIMITS_ROOT}/cpu/src",
    f"{HARDWARE_LIMITS_ROOT}/rocm/include",
    f"{HARDWARE_LIMITS_ROOT}/rocm/src",
)
HARDWARE_LIMITS_TEST_SCOPES = (
    f"{HARDWARE_LIMITS_ROOT}/common/publication_test_support.hpp",
    f"{HARDWARE_LIMITS_ROOT}/cpu/tests",
    f"{HARDWARE_LIMITS_ROOT}/rocm/tests",
)
HARDWARE_LIMITS_EXACT_TEST_FILES = (HARDWARE_LIMITS_TEST_SCOPES[0],)


def source_patterns_for_root(root: str) -> tuple[str, ...]:
    """Enumerate actual source representations for an admitted language root."""
    return {
        "rust": ("*.rs",),
        "python": ("*.py",),
        "cpp": tuple(f"*{suffix}" for suffix in sorted(CPP_SOURCE_SUFFIXES)),
        "mojo": ("*.mojo", "*.c", "*.h"),
        "julia": ("*.jl", "*.cpp"),
    }.get(PurePosixPath(root).parts[1], ("*.cs",))


def hardware_limits_designation() -> dict[str, object]:
    """The exact diagnostic unit; not an engine or a coverage exclusion."""
    return {
        "component_id": HARDWARE_LIMITS_COMPONENT_ID,
        "owner": "shared",
        "production_scopes": list(HARDWARE_LIMITS_PRODUCTION_SCOPES),
        "test_scopes": list(HARDWARE_LIMITS_TEST_SCOPES),
        "exact_test_files": list(HARDWARE_LIMITS_EXACT_TEST_FILES),
        "allowed_shared_packages": ["cryptography"],
    }


def hardware_limits_selected(repository_root: Path) -> bool:
    """Select the exact ordinary C++ layout designation when the layout declares it."""
    path = repository_root / "spec/cpp-package-layout.json"
    registered = _hardware_limits_registered(repository_root)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("native diagnostic layout is not regular")
    if not path.exists():
        if registered:
            raise ValueError("native diagnostic registration/layout selection differs")
        return False
    document = load_unique_json(path)
    if not isinstance(document, dict):
        raise ValueError("native diagnostic layout is not an object")
    rows = document.get("diagnostic_tools", [])
    selected = bool(rows != [])
    if registered is not None and selected != registered:
        raise ValueError("native diagnostic registration/layout selection differs")
    if selected and rows != [hardware_limits_designation()]:
        raise ValueError("native diagnostic designation differs")
    return selected


def _hardware_limits_registered(repository_root: Path) -> bool | None:
    """Join the ordinary component member when a real registry is present."""
    path = repository_root / "spec/quality-gates.json"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("native diagnostic quality registry is not regular")
    if not path.exists():
        return None
    document = load_unique_json(path)
    rows = document.get("components") if isinstance(document, dict) else None
    if not isinstance(rows, list):
        raise ValueError("native diagnostic quality component census is absent")
    return any(
        isinstance(row, dict) and row.get("component_id") == HARDWARE_LIMITS_COMPONENT_ID
        for row in rows
    )


def hardware_limits_source_kind(relative: str) -> str | None:
    """Classify exact files separately from directory prefixes; test is not exclusion."""
    for kind, scopes in (
        ("production", HARDWARE_LIMITS_PRODUCTION_SCOPES),
        ("test", HARDWARE_LIMITS_TEST_SCOPES),
    ):
        for scope in scopes:
            if relative == scope or (not Path(scope).suffix and relative.startswith(scope + "/")):
                return kind
    return None


def hardware_limits_source_paths(
    repository_root: Path,
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Extend the existing source census with the closed diagnostic unit's actual files."""
    if not hardware_limits_selected(repository_root):
        return (), ()
    production: list[Path] = []
    tests: list[Path] = []
    for path in regular_cpp_source_files(repository_root / HARDWARE_LIMITS_ROOT):
        kind = hardware_limits_source_kind(path.relative_to(repository_root).as_posix())
        if kind is None:
            raise ValueError(f"native diagnostic source is outside declared scopes: {path}")
        (production if kind == "production" else tests).append(path)
    all_paths = (*production, *tests)
    for scope in (*HARDWARE_LIMITS_PRODUCTION_SCOPES, *HARDWARE_LIMITS_TEST_SCOPES):
        declared = repository_root / scope
        if not any(
            path == declared if declared.suffix else declared in path.parents for path in all_paths
        ):
            raise ValueError(f"native diagnostic scope is empty: {scope}")
    return tuple(sorted(production)), tuple(sorted(tests))


def regular_cpp_source_files(family: Path) -> Iterator[Path]:
    """The same regular-file walk for the existing C++ family and diagnostic unit."""
    if family.is_symlink() or not family.is_dir():
        raise ValueError(f"C++ source root is not regular: {family}")
    for directory, directories, filenames in family.walk():
        for name in (*directories, *filenames):
            if (directory / name).is_symlink():
                raise ValueError(f"C++ source tree contains symlink: {directory / name}")
        for name in filenames:
            path = directory / name
            if not path.is_file():
                raise ValueError(f"C++ source tree contains nonregular file: {path}")
            if path.suffix in CPP_SOURCE_SUFFIXES:
                yield path


# Exact approved extraction ownership; inactive until both C++ engines are registered.
CPP_MULTI_ENGINE_ROOTS = (
    *(
        (f"src/cpp/{package}", "shared")
        for package in (
            "artifacts",
            "configuration",
            "contracts",
            "cryptography",
            "determinism",
            "diagnostics",
            "dtypes",
            "optimizer",
            "random_number_generation",
            "runner",
            "tensorpack",
        )
    ),
    *(
        (f"src/cpp/{engine}/{area}", f"engine:cpp_{engine}")
        for engine in ("hip", "kokkos")
        for area in ("include", "source")
    ),
)
# COV-001 two-engine C++ source census roots (26 production, 8 test).
CPP_PRODUCTION_ROOTS = tuple(
    f"src/cpp/{package}/{area}"
    for package in (
        "artifacts",
        "configuration",
        "contracts",
        "cryptography",
        "determinism",
        "diagnostics",
        "dtypes",
        "hip",
        "kokkos",
        "optimizer",
        "random_number_generation",
        "runner",
        "tensorpack",
    )
    for area in ("include", "source")
)
CPP_TEST_ROOTS = (
    *(
        f"src/cpp/{package}/tests"
        for package in (
            "configuration",
            "contracts",
            "diagnostics",
            "hip",
            "kokkos",
            "optimizer",
            "tensorpack",
        )
    ),
    "src/cpp/test",
)
# COV-001 hip_instrumentation_limitation: the paired Kokkos HIP-mode unit compiles
# with -system-headers-coverage, so llvm-cov also maps the non-owned C/C++ library, ROCm, ROCm SDK
# compiler and Kokkos headers it includes. They lie outside every owned root and denominator.
_STATIC_SYSTEM_HEADER_ROOTS = ("/usr/include/",)


def _canonical_root_prefix(raw: str) -> str | None:
    if not raw or "\\" in raw or "\0" in raw:
        return None
    candidate = PurePosixPath(raw)
    if not candidate.is_absolute() or ".." in candidate.parts:
        return None
    normalized = candidate.as_posix().rstrip("/")
    return normalized if normalized else None


def _add_sdk_prefixes(
    roots: list[str], raw: str, *, include_resolved_root: bool, suffix: str
) -> None:
    prefix = _canonical_root_prefix(raw)
    if prefix is None:
        return
    roots.append(f"{prefix}{suffix}")
    candidate = Path(prefix)
    if not candidate.is_dir():
        return
    resolved = candidate.resolve().as_posix().rstrip("/")
    if resolved:
        roots.append(f"{resolved}/" if include_resolved_root else f"{resolved}{suffix}")


def _kokkos_root_from_argv(argv: object) -> str | None:
    if not isinstance(argv, list):
        return None
    for argument in argv:
        if not isinstance(argument, str) or not argument.startswith(_KOKKOS_DIR_FLAG):
            continue
        prefix = _canonical_root_prefix(argument.removeprefix(_KOKKOS_DIR_FLAG))
        if prefix is None:
            return None
        cmake_dir = PurePosixPath(prefix)
        return (
            cmake_dir.parents[_KOKKOS_CMAKE_DEPTH - 1].as_posix()
            if len(cmake_dir.parents) >= _KOKKOS_CMAKE_DEPTH
            else None
        )
    return None


@functools.lru_cache(maxsize=8)
def _cov_kokkos_root(decision_path: Path) -> str | None:
    try:
        document = load_unique_json(decision_path)
    except StrictJsonError:
        return None
    execution = document.get("execution") if isinstance(document, dict) else None
    commands = execution.get("admitted_language_commands") if isinstance(execution, dict) else None
    if not isinstance(commands, list):
        return None
    for row in commands:
        if isinstance(row, dict) and row.get("id") == _KOKKOS_CONFIGURE_COMMAND_ID:
            return _kokkos_root_from_argv(row.get("argv"))
    return None


def _decision_path(repository_root: Path | None) -> Path:
    if repository_root is not None:
        candidate = repository_root / _COV_DECISION_RELATIVE
        if candidate.is_file():
            return candidate.resolve()
    return (_CHECKOUT_ROOT / _COV_DECISION_RELATIVE).resolve()


def cpp_system_header_roots(repository_root: Path | None = None) -> tuple[str, ...]:
    """Derive non-owned C/C++, ROCm, and COV-001 Kokkos system-header include prefixes."""
    roots = list(_STATIC_SYSTEM_HEADER_ROOTS)
    _add_sdk_prefixes(
        roots, DEFAULT_ROCM_ROOT.as_posix(), include_resolved_root=True, suffix="/include/"
    )
    kokkos_root = _cov_kokkos_root(_decision_path(repository_root))
    if kokkos_root is not None:
        _add_sdk_prefixes(roots, kokkos_root, include_resolved_root=False, suffix="/include/")
    return tuple(dict.fromkeys(roots))


def is_cpp_system_header(
    raw_path: object,
    workspace_prefix: str,
    *,
    repository_root: Path | None = None,
) -> bool:
    """Whether an LLVM filename is a canonical non-owned header under a system include root."""

    if not isinstance(raw_path, str) or raw_path.startswith(workspace_prefix):
        return False
    candidate = PurePosixPath(raw_path)
    return (
        raw_path.startswith(cpp_system_header_roots(repository_root))
        and "\\" not in raw_path
        and "\0" not in raw_path
        and candidate.as_posix() == raw_path
        and ".." not in candidate.parts
    )


# Exact .NET family extraction; each shared root has one owner.
DOTNET_FAMILY_ROOTS = (
    ("src/dotnet/Kamerton.Contracts", "shared"),
    ("src/dotnet/Kamerton.DataTypes", "shared"),
    ("src/dotnet/Kamerton.Diagnostics", "shared"),
    ("src/dotnet/Kamerton.Educational", "engine:dotnet_educational"),
    ("src/dotnet/Kamerton.Educational.Runner", "engine:dotnet_educational"),
    ("src/dotnet/Kamerton.Optimized", "engine:dotnet_optimized"),
    ("src/dotnet/Kamerton.Optimized.Runner", "engine:dotnet_optimized"),
    ("src/dotnet/Kamerton.OptimizerSupport", "shared"),
    ("src/dotnet/Kamerton.RandomNumberGeneration", "shared"),
    ("src/dotnet/Kamerton.RunnerSupport", "shared"),
    ("src/dotnet/Kamerton.SnapshotArtifacts", "shared"),
    ("src/dotnet/Kamerton.TensorPack", "shared"),
)
