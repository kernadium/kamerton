"""Rust activation and portable coverage-input integration tests."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core import (
    coverage_architecture,
    coverage_artifacts,
    coverage_gate,
)
from kamerton_quality.coverage_core.coverage_gate import CoveragePaths
from kamerton_quality.coverage_core.coverage_source import CoverageCounts
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_rust import coverage_rust, coverage_rust_input
from kamerton_quality.gate_registry import load_engine_ids

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SHA256 = "a" * 64


@pytest.mark.parametrize(
    ("native", "bridge", "expected"),
    [
        (None, None, ()),
        (b"Julia", None, ("julia-native-lcov.info",)),
        (None, b"bridge", ("julia-reactant-bridge-llvm-cov.json",)),
        (b"Julia", b"bridge", ("julia-native-lcov.info", "julia-reactant-bridge-llvm-cov.json")),
    ],
    ids=["base", "Julia-native", "Julia-bridge", "Julia-both"],
)
def test_should_preserve_retained_role_order_when_optional_julia_reports_join(
    native: bytes | None, bridge: bytes | None, expected: tuple[str, ...]
) -> None:
    # Given: all three base roles and an independently selected Julia report pair.
    # When: the existing retained extras helper projects the exact five-role extension.
    actual = coverage_rust_input.extra_evidence_names(b"Rust", b"canonical", b"CPP", native, bridge)
    # Then: base names and order remain literal, with only present Julia roles appended.
    assert actual == (
        "python-canonical-suite-coverage.json",
        "rust-llvm-cov.json",
        "cpp-llvm-cov.json",
        *expected,
    )


def _admitted_language_command() -> dict[str, object]:
    return {
        "activation_quality_component_id": coverage_rust_input.RUST_QUALITY_COMPONENT_ID,
        "argv": ["cargo", "llvm-cov"],
        "environment_id": "rust_coverage_child",
        "expected_exit": 0,
        "id": "rust_llvm_cov_json",
        "phase": "before_verify",
    }


def _execution(command: dict[str, object]) -> dict[str, object]:
    return {
        "admitted_language_commands": [_admitted_language_command()],
        "commands": [command],
        "shell": False,
    }


def _live_census() -> coverage_rust.RustCoverageCensus:
    engines = load_engine_ids(_REPOSITORY_ROOT / "spec/engines.json")
    return coverage_rust_input.build_census(
        _REPOSITORY_ROOT,
        _REPOSITORY_ROOT / "spec/source-ownership.json",
        engines,
    )


def _paths(root: Path) -> CoveragePaths:
    return CoveragePaths(
        checker_registry_path=root / "checker.json",
        configuration_path=root / "coverage.rc",
        decision_path=root / "decision.json",
        engine_registry_path=root / "engines.json",
        quality_lock_path=root / "quality.lock",
        quality_registry_path=root / "quality.json",
        source_ownership_path=root / "ownership.json",
    )


@pytest.mark.parametrize(
    ("dotnet_active", "rust_active", "expected"),
    (
        pytest.param(
            False,
            False,
            ("python=build/coverage/python/coverage.json",),
            id="python-only",
        ),
        pytest.param(
            True,
            False,
            (
                "python=build/coverage/python/coverage.json",
                "dotnet=build/coverage/dotnet/coverlet.json",
            ),
            id="python-and-dotnet",
        ),
        pytest.param(
            False,
            True,
            (
                "python=build/coverage/python/coverage.json",
                "rust=build/coverage/rust/llvm-cov.json",
            ),
            id="python-and-rust",
        ),
        pytest.param(
            True,
            True,
            (
                "python=build/coverage/python/coverage.json",
                "dotnet=build/coverage/dotnet/coverlet.json",
                "rust=build/coverage/rust/llvm-cov.json",
            ),
            id="python-dotnet-and-rust",
        ),
    ),
)
def test_should_preserve_exact_cli_input_forms_when_activation_combination_changes(
    dotnet_active: bool, rust_active: bool, expected: tuple[str, ...]
) -> None:
    # Given: one explicit .NET and Rust activation combination
    # When: the ordered CLI input forms are projected
    actual = coverage_rust_input.expected_cli_inputs(dotnet_active, rust_active)
    # Then: the projection matches the exact protected input forms
    assert actual == expected


def test_should_normalize_commands_when_rust_activates() -> None:
    # Given: the current three-input verify command shape
    verify_command = {
        "argv": [
            "verify",
            "--input",
            coverage_artifacts.PYTHON_CLI_INPUT,
            "--input",
            coverage_artifacts.PYTHON_CANONICAL_SUITE_CLI_INPUT,
            "--input",
            coverage_rust_input.RUST_CLI_INPUT,
            "--output-root",
            "evidence",
        ],
        "expected_exit": 0,
        "id": "coverage_verify",
    }
    execution = _execution(verify_command)
    base = coverage_rust_input.active_commands(execution, (), False)
    active = coverage_rust_input.active_commands(execution, (), True)
    # When: the normalized command is prepared again
    updated_execution = _execution(dict(active[-1]))
    repeated = coverage_rust_input.active_commands(updated_execution, (), True)
    # Then: inactive bytes are untouched and active input is exact and idempotent
    assert base == (verify_command,)
    assert active == repeated
    assert active[0]["id"] == "rust_llvm_cov_json"
    assert cast(list[str], active[-1]["argv"])[1:] == [
        "--input",
        coverage_artifacts.PYTHON_CLI_INPUT,
        "--input",
        coverage_artifacts.PYTHON_CANONICAL_SUITE_CLI_INPUT,
        "--input",
        coverage_rust_input.RUST_CLI_INPUT,
        "--output-root",
        "evidence",
    ]


@pytest.mark.parametrize(
    "inputs",
    (
        pytest.param((coverage_artifacts.PYTHON_CLI_INPUT,), id="python-only"),
        pytest.param(
            (coverage_artifacts.PYTHON_CLI_INPUT, coverage_rust_input.RUST_CLI_INPUT),
            id="python-and-rust",
        ),
        pytest.param(
            (coverage_rust_input.RUST_CLI_INPUT, coverage_artifacts.PYTHON_CLI_INPUT),
            id="rust-before-python",
        ),
    ),
)
def test_should_reject_verify_inputs_when_canonical_suite_input_is_absent_or_reordered(
    inputs: tuple[str, ...],
) -> None:
    # Given: a verify command declaring an incomplete or reordered input list
    forged = _execution(
        {
            "argv": [
                "verify",
                *(token for item in inputs for token in ("--input", item)),
                "--output-root",
                "evidence",
            ],
            "expected_exit": 0,
            "id": "coverage_verify",
        }
    )
    # When: active Rust commands are prepared
    with pytest.raises(coverage_artifacts.CoverageArtifactError, match="denominator differs"):
        # Then: only the current merged, canonical-suite and Rust input tuple is accepted
        coverage_rust_input.active_commands(forged, (), True)


def test_should_bind_complete_rust_censuses_and_source_inputs_when_fields_are_projected() -> None:
    # Given: the complete live Rust family
    census = _live_census()
    # When: active Rust input fields are projected
    fields = coverage_rust_input.input_fields(_REPOSITORY_ROOT, census)
    raw_files = cast(tuple[dict[str, object], ...], fields["rust_coverage_input_files"])
    raw_census = cast(dict[str, dict[str, list[object]]], fields["rust_coverage_source_census"])
    # Then: every census and ordinary Cargo/config input is bound
    assert tuple(cast(str, item["path"]) for item in raw_files) == (
        "spec/rust-package-layout.json",
        "src/rust/.cargo/config.toml",
        "src/rust/Cargo.lock",
        "src/rust/Cargo.toml",
        "src/rust/burn/Cargo.toml",
        "src/rust/configuration/Cargo.toml",
        "src/rust/contracts/Cargo.toml",
        "src/rust/cryptography/Cargo.toml",
        "src/rust/cubecl/Cargo.toml",
        "src/rust/cubecl/LLVM-BUNDLE.md",
        "src/rust/determinism/Cargo.toml",
        "src/rust/device_support/Cargo.toml",
        "src/rust/diagnostics/Cargo.toml",
        "src/rust/dtypes/Cargo.toml",
        "src/rust/educational/Cargo.toml",
        "src/rust/host_optimizer/Cargo.toml",
        "src/rust/host_parameters/Cargo.toml",
        "src/rust/host_runner/Cargo.toml",
        "src/rust/native_inputs/Cargo.toml",
        "src/rust/optimized/Cargo.toml",
        "src/rust/runner_support/Cargo.toml",
        "src/rust/runner_support/build_support/llvm_bundle.rs",
        "src/rust/runner_support/build_support/rustc_identity.rs",
        "src/rust/rust-toolchain.toml",
        "src/rust/ryu-js-ffi/Cargo.toml",
        "src/rust/tensorpack/Cargo.toml",
        "src/rust/wasm/Cargo.lock",
        "src/rust/wasm/Cargo.toml",
    )
    assert {name: len(document["files"]) for name, document in raw_census.items()} == {
        "nonreportable": len(census.nonreportable),
        "production": len(census.production),
        "reportable": len(census.reportable),
        "tests": len(census.tests),
    }
    assert raw_census["nonreportable"] == {
        "files": [{"path": row.path} for row in census.nonreportable]
    }
    assert all(
        isinstance(row, dict) and "sha256" in row for row in raw_census["production"]["files"]
    )
    manifest = cast(dict[str, object], fields["rust_coverage_nonreportable_manifest"])
    assert manifest["sha256"] == coverage_artifacts.sha256_bytes(
        (_REPOSITORY_ROOT / coverage_rust.RUST_NONREPORTABLE_PATH).read_bytes()
    )


def test_should_reject_post_bind_rust_input_drift_before_raw_loading_when_fields_change() -> None:
    # Given: active Rust input with one digest field changed after binding
    census = _live_census()
    digests = dict(coverage_rust_input.input_fields(_REPOSITORY_ROOT, census))
    digests["rust_coverage_adapter_version"] = -1
    request = coverage_rust_input.RustVerificationInput(
        _REPOSITORY_ROOT,
        _REPOSITORY_ROOT / coverage_rust.RUST_RAW_PATH,
        _REPOSITORY_ROOT / "spec/source-ownership.json",
        (coverage_rust_input.RUST_QUALITY_COMPONENT_ID,),
        load_engine_ids(_REPOSITORY_ROOT / "spec/engines.json"),
        digests,
    )
    # When: verification recomputes the bound fields
    with pytest.raises(
        coverage_rust_input.RustCoverageInputBindingError,
        match="COV001_RUST_POST_BIND_MUTATION",
    ):
        # Then: drift fails before any raw artifact can be accepted
        coverage_rust_input.load_raw_report(request)


def test_should_require_raw_path_exactly_when_quality_component_is_active() -> None:
    # Given: no active quality component and no Rust raw input
    inactive = coverage_rust_input.RustVerificationInput(
        Path(), None, Path("ownership.json"), (), (), {}
    )
    # When: the inactive bridge loads
    assert coverage_rust_input.load_raw_report(inactive) == (None, None)
    # Then: component and exact path must activate atomically
    with pytest.raises(coverage_rust_input.RustCoverageInputPathError):
        coverage_rust_input.load_raw_report(
            coverage_rust_input.RustVerificationInput(
                Path(),
                Path(coverage_rust.RUST_RAW_PATH),
                Path("ownership.json"),
                (),
                (),
                {},
            )
        )
    with pytest.raises(coverage_rust_input.RustCoverageInputPathError):
        coverage_rust_input.load_raw_report(
            coverage_rust_input.RustVerificationInput(
                Path(),
                None,
                Path("ownership.json"),
                (coverage_rust_input.RUST_QUALITY_COMPONENT_ID,),
                (),
                {},
            )
        )


def test_should_activate_gate_input_from_component_and_never_engine_registry_when_sources_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: generic census and file identities isolated from registry contents
    decision: dict[str, object] = {"execution": {"test_reuse": {}}}
    _paths(tmp_path).quality_registry_path.write_text(
        '{"components": [], "shared_component_minimums": {}}'
    )
    monkeypatch.setattr(coverage_gate, "load_coverage_decision", lambda _paths: decision)
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root: {
            key: "a" * (40 if key.startswith("source_") else 64)
            for key in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )
    monkeypatch.setattr(coverage_gate, "build_census", lambda *_args: ((), ()))
    monkeypatch.setattr(coverage_gate, "sha256_file", lambda _path: _SHA256)
    rust_census = coverage_rust.RustCoverageCensus((), (), (), ())
    observed_decisions: list[object] = []

    def collected_census(*args: object) -> coverage_rust.RustCoverageCensus:
        observed_decisions.append(args[-1])
        return rust_census

    monkeypatch.setattr(coverage_rust_input, "build_census", collected_census)
    monkeypatch.setattr(coverage_rust_input, "input_fields", lambda *_args: {"rust_bound": True})
    # When: Rust is an engine only, then a quality component only
    monkeypatch.setattr(
        coverage_gate, "load_engine_ids", lambda _path, **_kwargs: ("rust_educational",)
    )
    monkeypatch.setattr(
        coverage_architecture,
        "input_fields",
        lambda *_args: {
            "active_arch_001_sha256": _SHA256,
            "architecture_conformance_artifact_set_sha256": _SHA256,
        },
    )
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())
    _digest, engine_only, _production, _tests = coverage_gate.coverage_input(
        tmp_path, _paths(tmp_path)
    )
    monkeypatch.setattr(coverage_gate, "load_engine_ids", lambda _path, **_kwargs: ())
    monkeypatch.setattr(
        coverage_rust_input,
        "load_component_ids",
        lambda *_args: (coverage_rust_input.RUST_QUALITY_COMPONENT_ID,),
    )
    _digest, component_only, _production, _tests = coverage_gate.coverage_input(
        tmp_path, _paths(tmp_path)
    )
    # Then: only quality-component presence activates Rust coverage input
    assert "rust_bound" not in engine_only
    assert component_only["rust_bound"] is True
    assert observed_decisions == [decision]


def test_should_leave_python_only_raw_identity_shape_unchanged_when_rust_is_inactive() -> None:
    # Given: ordinary Python-only raw identities and observed tools
    identities = {"python": {"semantic_sha256": _SHA256}}
    observed = {"coverage": "7.18.0"}
    # When: inactive Rust helpers project those objects
    projected_identities = coverage_rust_input.with_raw_report_identity(identities, None, None)
    projected_tools = coverage_rust_input.with_observed_tool_versions(observed, identities)
    # Then: the original objects and byte shape are preserved exactly
    assert projected_identities is identities
    assert projected_tools is observed


@pytest.mark.parametrize(
    "raw_bytes",
    (None, b'{"rust":true}'),
    ids=("raw-absent", "report-absent"),
)
def test_should_reject_partial_rust_raw_identity_when_only_one_input_exists(
    raw_bytes: bytes | None,
) -> None:
    # Given: exactly one half of the raw-bytes and validated-report identity pair.
    report = (
        coverage_rust.RustCoverageReport((), CoverageCounts(1, 1, 1, 1), "tool")
        if raw_bytes is None
        else None
    )

    # When: the normalized identity is projected.
    with pytest.raises(coverage_artifacts.CoverageArtifactError, match="partial Rust"):
        # Then: no unbound raw or semantic identity can enter the normalized report.
        coverage_rust_input.with_raw_report_identity({}, raw_bytes, report)


def test_should_add_semantic_rust_raw_and_tool_identities_when_active() -> None:
    # Given: a normalized Rust report carrying its producer-recorded version
    report = coverage_rust.RustCoverageReport(
        (), CoverageCounts(1, 1, 1, 1), "development-build+local"
    )
    # When: portable raw identity and observed-tool fields are projected
    identities = coverage_rust_input.with_raw_report_identity(
        coverage_artifacts.normalized_raw_identities(b'{"python":true}', _SHA256),
        b'{"rust":true}',
        report,
    )
    tools = coverage_rust_input.with_observed_tool_versions({}, identities)
    # Then: the arbitrary nonempty version is recorded without bespoke enforcement
    assert set(cast(dict[str, object], identities["rust"])) == {
        "adapter_version",
        "format_version",
        "path",
        "raw_sha256",
        "retained_name",
        "semantic_sha256",
        "tool_version",
    }
    assert tools == {
        "cargo_llvm_cov": "development-build+local",
        "llvm_coverage_export": "3.1.0",
        "rust_coverage_adapter": 1,
    }
