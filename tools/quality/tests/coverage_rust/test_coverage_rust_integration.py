"""Rust coverage contribution integration with the shared COV-001 arithmetic."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core.coverage_gate import PythonRawReports, evaluate_raw_report
from kamerton_quality.coverage_core.coverage_source import CensusFile, CoverageCounts
from kamerton_quality.coverage_rust.coverage_rust import (
    RUST_PRODUCTION_ROOTS,
    RustCoverageReport,
    RustFileCoverage,
    RustMissingSourceReportError,
    RustNondeterministicPathError,
    _file_coverage,
    _normalized_filename,
    build_rust_census,
    project_rust_coverage,
)
from kamerton_quality.coverage_rust_build import auxiliary

from tools.quality.tests.rust_inputs.rust_source_inputs_test_support import (
    _rust_fixture_environment,
)


def _python_report() -> dict[str, object]:
    return {
        "files": {
            "source.py": {
                "excluded_lines": [],
                "summary": {
                    "covered_branches": 0,
                    "covered_lines": 100,
                    "excluded_lines": 0,
                    "num_branches": 0,
                    "num_statements": 100,
                },
            }
        },
        "meta": {"branch_coverage": True, "version": "7.18.0"},
    }


def test_should_reject_census_when_one_declared_rust_root_is_missing(tmp_path: Path) -> None:
    # Given: all but one of the declared Rust production roots
    for root in RUST_PRODUCTION_ROOTS[:-1]:
        (tmp_path / root).mkdir(parents=True)
    # When: the complete family census is requested
    with pytest.raises(
        RustMissingSourceReportError,
        match="COV001_RUST_MISSING_SOURCE_REPORT",
    ):
        # Then: one populated root cannot mask an absent declared root
        build_rust_census(tmp_path, ())


def test_should_reject_census_when_pruned_cargo_target_is_a_symlink(tmp_path: Path) -> None:
    # Given: all declared roots and a target path redirected outside the family
    for root in RUST_PRODUCTION_ROOTS:
        (tmp_path / root).mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "src/rust/target").symlink_to(outside, target_is_directory=True)
    # When: the family walk prepares its exact Cargo-output exclusion
    with pytest.raises(
        RustNondeterministicPathError,
        match="COV001_RUST_NONDETERMINISTIC_PATH",
    ):
        # Then: an exclusion path cannot redirect the census outside the workspace
        build_rust_census(tmp_path, ())


@pytest.mark.parametrize(
    ("engine_ids", "rust_owner", "include_in_aggregate", "expected_covered_units"),
    (
        pytest.param((), "shared", False, 100, id="pre-registration"),
        pytest.param(
            ("rust_educational",),
            "engine:rust_educational",
            True,
            165,
            id="registered",
        ),
    ),
)
def test_should_change_rust_aggregation_when_registration_changes(
    tmp_path: Path,
    engine_ids: tuple[str, ...],
    rust_owner: str,
    include_in_aggregate: bool,
    expected_covered_units: int,
) -> None:
    # Given: fully covered Python and Rust with an explicit registration-dependent projection
    source = tmp_path / "source.py"
    source.write_text("value = 1\n", encoding="utf-8")
    python_census = (CensusFile("source.py", 10, "a" * 64, "shared"),)
    rust_source = CensusFile("src/rust/contracts/src/lib.rs", 10, "b" * 64, rust_owner)
    rust_counts = CoverageCounts(64, 64, 1, 1)
    rust_report = RustCoverageReport((RustFileCoverage(rust_source, rust_counts),), rust_counts)
    contribution = project_rust_coverage(
        rust_report,
        engine_ids,
        include_in_aggregate=include_in_aggregate,
    )
    # When: the shared aggregate evaluates the normalized Rust contribution
    result = evaluate_raw_report(
        tmp_path,
        PythonRawReports(_python_report(), _python_report()),
        python_census,
        engine_ids,
        (contribution,),
    )
    # Then: Rust is always disclosed but enters aggregate arithmetic only after registration
    assert result["language_totals"] == [
        {
            "counts": {
                "covered_branches": 1,
                "covered_statements": 64,
                "covered_units": 65,
                "total_branches": 1,
                "total_statements": 64,
                "total_units": 65,
            },
            "language_id": "rust",
        }
    ]
    aggregate = cast(dict[str, object], result["aggregate"])
    aggregate_counts = cast(dict[str, int], aggregate["counts"])
    assert aggregate_counts["covered_units"] == expected_covered_units
    assert result["status"] == "passed"


def _export_standalone_filenames(
    root: Path,
    wasm_dir: Path,
    flags: list[str],
    label: str,
) -> list[str]:
    child = _rust_fixture_environment(root)
    rustc = Path(child["CARGO_HOME"]) / "bin/rustc"
    sysroot = Path(
        subprocess.check_output(
            [str(rustc), "+nightly-2026-08-27", "--print", "sysroot"],
            env=child,
            text=True,
        ).strip()
    )
    tool_bin = sysroot / "lib/rustlib/x86_64-unknown-linux-gnu/bin"
    binary = root / f"{label}-test-bin"
    profraw = root / f"{label}.profraw"
    profdata = root / f"{label}.profdata"
    linker = child.get("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER")
    compile_argv = [
        str(rustc),
        "+nightly-2026-08-27",
        "--edition=2024",
        "--test",
        "src/lib.rs",
        "-o",
        str(binary),
        *(["-C", f"linker={linker}"] if linker else []),
        *flags,
    ]
    subprocess.run(compile_argv, cwd=wasm_dir, env=child, check=True, capture_output=True)
    subprocess.run(
        [str(binary)],
        cwd=wasm_dir,
        env={**child, "LLVM_PROFILE_FILE": str(profraw)},
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [str(tool_bin / "llvm-profdata"), "merge", "-sparse", str(profraw), "-o", str(profdata)],
        cwd=root,
        env=child,
        check=True,
        capture_output=True,
    )
    exported = subprocess.check_output(
        [
            str(tool_bin / "llvm-cov"),
            "export",
            "--summary-only",
            "--format=text",
            f"--instr-profile={profdata}",
            str(binary),
        ],
        cwd=root,
        env=child,
        text=True,
    )
    document = json.loads(exported)
    return [str(entry["filename"]) for entry in document["data"][0]["files"]]


@pytest.mark.rust_coverage_toolchain
def test_should_emit_canonical_wasm_paths_when_standalone_rustflags_remap_cwd(
    tmp_path: Path,
) -> None:
    # Given: a standalone crate under src/rust/wasm compiled with cwd at its own manifest root.
    wasm_dir = tmp_path / "src/rust/wasm"
    source = wasm_dir / "src/lib.rs"
    source.parent.mkdir(parents=True)
    source.write_text(
        "pub fn double(v: i32) -> i32 { if v > 0 { v + v } else { 0 } }\n"
        "#[test] fn covers() { assert_eq!(double(2), 4); assert_eq!(double(0), 0); }\n",
        encoding="utf-8",
    )
    workspace_flags = "\x1f".join(
        (
            "-C",
            "instrument-coverage",
            "-Z",
            "coverage-options=branch",
            "--cfg=coverage",
            "--cfg=coverage_nightly",
            "--remap-path-prefix",
            f"{tmp_path}/src/rust/=",
        )
    )
    fixed_flags = auxiliary._standalone_rustflags(tmp_path, workspace_flags).split("\x1f")
    # When: nightly rustc and llvm-cov export both the fixed and workspace-only standalone builds.
    fixed_files = _export_standalone_filenames(tmp_path, wasm_dir, fixed_flags, "fixed")
    buggy_files = _export_standalone_filenames(
        tmp_path, wasm_dir, workspace_flags.split("\x1f"), "buggy"
    )
    # Then: standalone flags emit canonical wasm/src/lib.rs while workspace-only doubles wasm/.
    assert fixed_files == ["wasm/src/lib.rs"]
    assert _normalized_filename(fixed_files[0]) == "src/rust/wasm/src/lib.rs"
    assert buggy_files == ["wasm/wasm/src/lib.rs"]
    census_file = CensusFile("src/rust/wasm/src/lib.rs", 10, "a" * 64, "shared")
    with pytest.raises(RustNondeterministicPathError, match="outside the Rust census"):
        _file_coverage(
            {"filename": buggy_files[0], "summary": {}},
            {census_file.path: census_file},
            frozenset({census_file.path}),
            frozenset(),
        )


def test_should_exclude_nightly_wasm_coverage_when_public_rust_toolchain_is_selected() -> None:
    # Given: the live pytest configuration, the nightly test node, and a public Rust witness.
    repository_root = Path(__file__).resolve().parents[4]
    target_file = "tools/quality/tests/coverage_rust/test_coverage_rust_integration.py"
    witness_file = "tools/quality/tests/rust_inputs/test_make_escaping.py"
    target_node = (
        f"{target_file}::test_should_emit_canonical_wasm_paths_when_standalone_rustflags_remap_cwd"
    )
    ordinary_node = (
        f"{target_file}::test_should_reject_census_when_one_declared_rust_root_is_missing"
    )
    witness_node = (
        f"{witness_file}::"
        "test_should_keep_literal_source_names_when_real_rustc_emits_make_dependencies"
    )
    environment = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": (
            "canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src"
        ),
    }

    def _collect_nodes(*selector_args: str) -> set[str]:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "--strict-config",
                "--strict-markers",
                "--collect-only",
                "-q",
                *selector_args,
            ],
            cwd=repository_root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
        return {line.strip() for line in result.stdout.splitlines() if "::" in line}

    # When: pytest collects with -m rust_toolchain, default addopts, and -m "not timing".
    public_nodes = _collect_nodes("-m", "rust_toolchain", target_file, witness_file)
    default_nodes = _collect_nodes(target_file)
    coverage_nodes = _collect_nodes("-m", "not timing", target_file)
    # Then: every selector succeeds cleanly; only not timing collects the nightly node.
    assert public_nodes == {witness_node}
    assert ordinary_node in default_nodes
    assert target_node not in default_nodes
    assert target_node in coverage_nodes
