"""Real Rust subprocess controls used by coverage mutations."""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from ..coverage_core.coverage_gate import (
    canonical_json_bytes,
    passes_threshold,
    write_canonical_json,
)
from ..coverage_core.coverage_source import CensusFile, CoverageCounts
from ..gate_registry import RegistryError
from . import coverage_rust, coverage_rust_environment

_BRANCH_PROBE_FIXTURE = Path("tools/quality/tests/fixtures/coverage/rust-branch-miss")
_EXPECTED_BRANCH_PROBE = CoverageCounts(9, 10, 1, 2)
_RUNNER_RECEIPT = Path("build/coverage/tmp/rust-mutation-runner.json")
_RUNNER_RECEIPT_SCHEMA = "kamerton.coverage-rust-mutation-runner/v1"
_REQUIRED_RUNNER_NAMES = ("CARGO_HOME", "PATH", "RUSTUP_HOME")
_RUNNER_NAMES = (*_REQUIRED_RUNNER_NAMES, "KAMERTON_LLVM_DATA_HOME")
_COLLECTOR_OUTPUT_NAMES = frozenset(
    {"LLVM_PROFILE_FILE", "CARGO_LLVM_COV_TARGET_DIR", "CARGO_LLVM_COV_BUILD_DIR"}
)


def _runner_values(runner_environment: Mapping[str, str]) -> dict[str, str]:
    return {
        name: runner_environment.get(name, "")
        for name in _RUNNER_NAMES
        if name in _REQUIRED_RUNNER_NAMES or name in runner_environment
    }


def _runner_environment() -> Mapping[str, str] | None:
    values = _runner_values(os.environ)
    roots_present = tuple(bool(values[name]) for name in ("CARGO_HOME", "RUSTUP_HOME"))
    if not any(roots_present):
        return None
    if not all(roots_present) or not values["PATH"]:
        raise coverage_rust_environment.RustEnvironmentError(
            "Rust mutation runner roots are absent"
        )
    return values


def stage_runner_environment(
    repository_root: Path,
    runner_environment: Mapping[str, str],
    activated: coverage_rust_environment.RustCoverageEnvironment,
) -> None:
    """Retain the authenticated Rust runner inputs for a .NET-closed child."""

    values = _runner_values(runner_environment)
    if (
        any(not value for value in values.values())
        or values["CARGO_HOME"] != activated.child["CARGO_HOME"]
        or values["RUSTUP_HOME"] != activated.child["RUSTUP_HOME"]
    ):
        raise coverage_rust_environment.RustEnvironmentError("Rust mutation runner roots differ")
    receipt_path = repository_root / _RUNNER_RECEIPT
    if receipt_path.is_symlink() or (receipt_path.exists() and not receipt_path.is_file()):
        raise coverage_rust_environment.RustEnvironmentError(
            "Rust mutation runner receipt is unsafe"
        )
    receipt_path.unlink(missing_ok=True)
    write_canonical_json(
        receipt_path,
        {
            "environment": values,
            "schema": _RUNNER_RECEIPT_SCHEMA,
        },
    )


def _receipt_environment(repository_root: Path) -> Mapping[str, str]:
    receipt_path = repository_root / _RUNNER_RECEIPT
    try:
        content = receipt_path.read_bytes()
        document = loads_unique_json(content.decode("utf-8", errors="strict"))
    except (OSError, UnicodeError, StrictJsonError) as error:
        raise coverage_rust_environment.RustEnvironmentError(
            "Rust mutation runner receipt is absent"
        ) from error
    if (
        receipt_path.is_symlink()
        or not isinstance(document, dict)
        or set(document) != {"environment", "schema"}
        or document.get("schema") != _RUNNER_RECEIPT_SCHEMA
        or canonical_json_bytes(document) != content
    ):
        raise coverage_rust_environment.RustEnvironmentError("Rust mutation runner receipt differs")
    values = document.get("environment")
    if (
        not isinstance(values, dict)
        or set(values) not in (set(_REQUIRED_RUNNER_NAMES), set(_RUNNER_NAMES))
        or not all(isinstance(value, str) and value for value in values.values())
    ):
        raise coverage_rust_environment.RustEnvironmentError("Rust mutation runner receipt differs")
    return values


def _activated_environment(
    repository_root: Path,
) -> coverage_rust_environment.RustCoverageEnvironment:
    runner = _runner_environment()
    selected = runner if runner is not None else _receipt_environment(repository_root)
    return coverage_rust_environment.activate_rust_environment(
        repository_root,
        selected,
        Path(selected["CARGO_HOME"]),
        Path(selected["RUSTUP_HOME"]),
    )


def _write_branch_probe(repository_root: Path, directory: Path) -> tuple[Path, Path]:
    fixture = repository_root / _BRANCH_PROBE_FIXTURE
    for relative in ("Cargo.toml", "Cargo.lock", "src/lib.rs"):
        destination = directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((fixture / relative).read_bytes())
    return directory / "src/lib.rs", directory / "Cargo.toml"


def execute_branch_miss(repository_root: Path, directory: Path) -> str:
    """Run the retained nightly branch probe and require its measured 10/12 result."""

    source, manifest = _write_branch_probe(repository_root, directory)
    raw_path = directory / "llvm-cov.json"
    activated = _activated_environment(repository_root)
    logical_argv = (
        "cargo",
        "+nightly-2026-08-27",
        "llvm-cov",
        "--manifest-path",
        manifest.as_posix(),
        "--all-targets",
        "--locked",
        "--offline",
        "--branch",
        "--json",
        "--summary-only",
        "--remap-path-prefix",
        "--failure-mode",
        "any",
        "--no-default-ignore-filename-regex",
        "--color",
        "never",
        "--output-path",
        raw_path.as_posix(),
    )
    process_argv = coverage_rust_environment.require_cargo_process_argv(
        logical_argv, activated.host
    )
    # This external fixture is not owned by shipping-workspace cleanup.
    child = {
        name: value
        for name, value in activated.child.items()
        if name not in _COLLECTOR_OUTPUT_NAMES
    }
    child["CARGO_TARGET_DIR"] = (directory / "target").resolve().as_posix()
    result = subprocess.run(
        process_argv,
        cwd=repository_root,
        env=child,
        check=False,
        capture_output=True,
        shell=False,
    )
    if result.returncode != 0:
        return "NOT_REJECTED"
    try:
        document = loads_unique_json(raw_path.read_text(encoding="utf-8"))
    except OSError, UnicodeError, StrictJsonError:
        return "NOT_REJECTED"
    if not isinstance(document, dict):
        return "NOT_REJECTED"
    source_bytes = source.read_bytes()
    census_source = CensusFile(
        "src/rust/src/lib.rs",
        len(source_bytes),
        hashlib.sha256(source_bytes).hexdigest(),
        "shared",
    )
    census = coverage_rust.RustCoverageCensus((census_source,), (), (census_source,), ())
    try:
        report = coverage_rust.parse_llvm_report(document, census, manifest)
    except coverage_rust.RustCoverageError:
        return "NOT_REJECTED"
    missed = report.counts == _EXPECTED_BRANCH_PROBE and not passes_threshold(report.counts, 9_000)
    return "COV001_RUST_BRANCH_MISS" if missed else "NOT_REJECTED"


def run_clean_control(repository_root: Path) -> None:
    """Authenticate and execute the locked native Rust link control."""

    activated = _activated_environment(repository_root)
    logical_argv = (
        "cargo",
        "+nightly-2026-08-27",
        "test",
        "--manifest-path",
        "src/rust/Cargo.toml",
        "--workspace",
        "--all-targets",
        "--locked",
        "--offline",
        "--target",
        "x86_64-unknown-linux-gnu",
        "--no-run",
    )
    process_argv = coverage_rust_environment.require_cargo_process_argv(
        logical_argv, activated.host
    )
    result = subprocess.run(
        process_argv,
        cwd=repository_root,
        env=activated.child,
        check=False,
        capture_output=True,
        shell=False,
    )
    if result.returncode != 0:
        raise RegistryError(
            "Rust coverage closed-environment control failed "
            f"(exit {result.returncode}); stdout={result.stdout.decode(errors='replace')}; "
            f"stderr={result.stderr.decode(errors='replace')}"
        )


__all__ = ["execute_branch_miss", "run_clean_control", "stage_runner_environment", "subprocess"]
