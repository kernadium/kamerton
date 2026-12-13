"""Behavior-preserving helper boundaries retain public identity and complete verification inputs."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_quality.coverage_core import coverage_guarantees
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.source_audit.source_audit import audit_python_file

_SOURCE = Path(__file__).resolve().parents[4]
_PREFIX = "tools/quality/src/kamerton_quality/"
_HELPERS = (
    "architecture_edges/architecture_edges_rust_units.py",
    "architecture_edges/architecture_edges_rust_manifest.py",
    "architecture_edges/architecture_edges_units.py",
    "architecture_edges/architecture_edges_numeric_owners.py",
    "checker_controls/checker_controls.py",
    "checker_controls/checker_dotnet_fixtures.py",
    "coverage_core/coverage_artifacts.py",
    "coverage_execution/coverage_command_policy.py",
    "coverage_dotnet/coverage_dotnet.py",
    "coverage_dotnet/coverage_dotnet_model.py",
    "coverage_dotnet/coverage_dotnet_build.py",
    "coverage_dotnet/coverage_dotnet_build_inputs.py",
    "coverage_core/coverage_gate.py",
)
_COMPONENTS = tuple(
    QualityComponent(name, "interpreted", Path(path), {}, SourceBudgets(450, 80, 300, 10))
    for name, path in (
        ("quality_tools", "tools/quality"),
        ("rust_burn", "src/rust/burn"),
        ("dotnet_educational", "src/dotnet"),
        ("cpp_hip", "src/cpp"),
        ("julia", "src/julia"),
        ("python_triton", "src/python/triton"),
        ("python_jax", "src/python/jax"),
        ("python_iree", "src/python/iree"),
        ("smoke_harness", "tools/test-harness"),
    )
)


@pytest.mark.parametrize(
    "original,extracted,symbol",
    (
        pytest.param(
            "architecture_edges.architecture_edges_rust_units",
            "architecture_edges.architecture_edges_rust_manifest",
            "_manifest_dependencies",
            id="cargo-manifests",
        ),
        pytest.param(
            "architecture_edges.architecture_edges_units",
            "architecture_edges.architecture_edges_numeric_owners",
            "_numeric_canonical_import_owners",
            id="canonical-checking-owners",
        ),
        pytest.param(
            "checker_controls.checker_controls",
            "checker_controls.checker_dotnet_fixtures",
            "seed_dotnet_coverage_input",
            id="isolated-dotnet-fixtures",
        ),
        pytest.param(
            "coverage_core.coverage_artifacts",
            "coverage_execution.coverage_command_policy",
            "active_commands",
            id="command-activation",
        ),
        pytest.param(
            "coverage_dotnet.coverage_dotnet",
            "coverage_dotnet.coverage_dotnet_model",
            "DotnetCoverageReport",
            id="coverage-records",
        ),
        pytest.param(
            "coverage_dotnet.coverage_dotnet_build",
            "coverage_dotnet.coverage_dotnet_build_inputs",
            "static_input_fields",
            id="build-inputs",
        ),
    ),
)
def test_should_preserve_entry_identity_when_helper_implementation_moves(
    original: str,
    extracted: str,
    symbol: str,
) -> None:
    # Given: Existing callers keep their old module's callable or record identity.
    previous = importlib.import_module("kamerton_quality." + original)
    current = importlib.import_module("kamerton_quality." + extracted)
    # When: Both entry points resolve the extracted implementation.
    previous_entry, current_entry = getattr(previous, symbol), getattr(current, symbol)
    # Then: There is one implementation, not a second independently drifting adapter.
    assert previous_entry is current_entry


@pytest.mark.parametrize(
    "language,loader_name,error_name",
    (
        pytest.param("cpp", "load_nonreportable", "CppUnboundExclusionError", id="cpp"),
        pytest.param("rust", "_load_nonreportable", "RustUnboundExclusionError", id="rust"),
        pytest.param("dotnet", "_load_nonreportable", "DotnetUnboundExclusionError", id="dotnet"),
        pytest.param("julia", "_nonreportable", "JuliaExclusionError", id="julia"),
    ),
)
@pytest.mark.parametrize(
    "mutation",
    (None, "reason", "foreign", "pin", "empty-reason", "not-object"),
    ids=("path-only", "short-reason", "unknown-source", "static-pin", "empty-reason", "not-object"),
)
def test_should_share_path_validation_when_native_membership_rows_are_loaded(
    tmp_path: Path, language: str, loader_name: str, error_name: str, mutation: str | None
) -> None:
    # Given: each real language loader and the same isolated live production entry.
    module = importlib.import_module(f"kamerton_quality.coverage_{language}.coverage_{language}")
    source_type = module.DotnetSourceFile if language == "dotnet" else module.CensusFile
    source = source_type("src/current", 4, "a" * 64, "shared")
    row: object = {"path": source.path}
    if mutation == "reason":
        row = {"path": source.path, "reason": "declarations only"}
    elif mutation == "foreign":
        row = {"path": "src/unknown"}
    elif mutation == "pin":
        row = {"path": source.path, "sha256": "a" * 64}
    elif mutation == "empty-reason":
        row = {"path": source.path, "reason": " "}
    elif mutation == "not-object":
        row = source.path
    manifest = tmp_path / (language + "-nonreportable.json")
    manifest.write_bytes(
        rfc8785.dumps(cast(Any, {"files": [row], "revision": 1}))
        + (b"\n" if language in {"dotnet", "rust"} else b"")
    )
    # When: the actual canonical manifest loader resolves its path membership.
    loader = getattr(module, loader_name)
    # Then: valid rows preserve the original source; malformed rows teach the same safe remedy.
    if mutation in (None, "reason"):
        assert loader(manifest, {source.path: source}) == (source,)
    else:
        with pytest.raises(getattr(module, error_name)) as refused:
            loader(manifest, {source.path: source})
        message = str(refused.value)
        assert str(manifest) in message
        expected_path = {"foreign": "src/unknown", "not-object": "None"}.get(
            mutation, "src/current"
        )
        assert expected_path in message
        assert "denominator" in message and "do not add byte pins" in message
        assert "non-waivable" in message and "actual compiler/export checks" in message


@pytest.mark.parametrize(
    "language,loader_name,error_name,expects_newline",
    (
        pytest.param("cpp", "load_nonreportable", "CppUnboundExclusionError", False, id="cpp"),
        pytest.param("rust", "_load_nonreportable", "RustUnboundExclusionError", True, id="rust"),
        pytest.param(
            "dotnet", "_load_nonreportable", "DotnetUnboundExclusionError", True, id="dotnet"
        ),
        pytest.param("julia", "_nonreportable", "JuliaExclusionError", False, id="julia"),
    ),
)
def test_should_enforce_manifest_newline_policy_when_nonreportable_manifest_is_loaded(
    tmp_path: Path,
    language: str,
    loader_name: str,
    error_name: str,
    expects_newline: bool,
) -> None:
    # Given: a canonical manifest whose trailing newline mismatches the language policy.
    module = importlib.import_module(f"kamerton_quality.coverage_{language}.coverage_{language}")
    source_type = module.DotnetSourceFile if language == "dotnet" else module.CensusFile
    source = source_type("src/current", 4, "a" * 64, "shared")
    manifest = tmp_path / (language + "-nonreportable.json")
    manifest.write_bytes(
        rfc8785.dumps(cast(Any, {"files": [{"path": source.path}], "revision": 1}))
        + (b"" if expects_newline else b"\n")
    )
    # When: the shared nonreportable manifest loader validates canonical bytes.
    loader = getattr(module, loader_name)
    # Then: mismatched newline bytes raise the language's own unbound-exclusion error.
    with pytest.raises(getattr(module, error_name), match="not canonical"):
        loader(manifest, {source.path: source})


@pytest.mark.parametrize(
    "mutation",
    (None, "object", "aggregate", "arithmetic", "rows", "duplicate", "minimum", "nonempty", "core"),
    ids=(
        "current",
        "not-object",
        "overall-floor",
        "integer-boolean",
        "not-array",
        "duplicate-owner",
        "zero-minimum",
        "empty-allowed",
        "core-boolean",
    ),
)
def test_should_preserve_coverage_guarantees_when_plain_conditions_replace_boolean_checks(
    mutation: str | None,
) -> None:
    # Given: the actual current COV guarantees and one adjacent invalid value, if selected.
    decision = json.loads((_SOURCE / "spec/decisions/COV-001.json").read_bytes())
    thresholds = decision["thresholds"]
    if mutation == "object":
        decision["thresholds"] = []
    elif mutation == "aggregate":
        thresholds["aggregate"] = {}
    elif mutation == "arithmetic":
        thresholds["integer_arithmetic_only"] = 1
    elif mutation == "rows":
        thresholds["protected_source_subfloors"] = {}
    elif mutation == "duplicate":
        thresholds["protected_source_subfloors"].append(thresholds["protected_source_subfloors"][0])
    elif mutation == "minimum":
        thresholds["protected_source_subfloors"][0]["minimum_basis_points"] = 0
    elif mutation == "nonempty":
        thresholds["protected_source_subfloors"][0]["requires_total_units_greater_than_zero"] = 1
    elif mutation == "core":
        decision["execution"]["python_coverage_core"]["actual_core_required"] = 1
    # When: the guarantee reader checks fixed coverage floors directly.
    # Then: current values pass; shape, strict booleans and protected floors stay enforced.
    if mutation is None:
        coverage_guarantees.verify_coverage_guarantees(decision)
    else:
        with pytest.raises(coverage_guarantees.CoverageGuaranteeError) as refused:
            coverage_guarantees.verify_coverage_guarantees(decision)
        assert refused.value.rule_id == coverage_guarantees.COVERAGE_FLOOR_CHANGED
        assert refused.value.subject == "COV-001"


def test_should_enforce_unchanged_budgets_when_all_extracted_helpers_are_checked() -> None:
    # Given: The same registered budgets apply to old entry modules and new helper modules.
    findings = [
        finding
        for name in _HELPERS
        for finding in audit_python_file(
            _SOURCE / (_PREFIX + name), SourceBudgets(450, 80, 300, 10)
        )
    ]
    # When: The actual source checker scans both sides of every extraction.
    # Then: No exemption, relaxed ceiling or moved oversized implementation is required.
    assert findings == []


@pytest.mark.parametrize(
    "helper",
    _HELPERS,
    ids=[
        "architecture-edges-rust-units",
        "architecture-edges-rust-manifest",
        "architecture-edges-units",
        "architecture-edges-numeric-owners",
        "checker-controls",
        "checker-dotnet-fixtures",
        "coverage-artifacts",
        "coverage-command-policy",
        "coverage-dotnet",
        "coverage-dotnet-model",
        "coverage-dotnet-build",
        "coverage-dotnet-build-inputs",
        "coverage-gate",
    ],
)
def test_should_bind_all_verification_helpers_when_actual_consumed_inputs_are_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    helper: str,
) -> None:
    # Given: Known verifier helpers, a shared input and real registered owner IDs.
    paths = tuple(_PREFIX + name for name in _HELPERS)
    for relative in (*paths, "shared-input"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("before")
    monkeypatch.setattr(selection, "_git", lambda *_args: (*paths, "shared-input"))
    identity = selection.RuntimeIdentity("sha256:" + "1" * 64, {"python": "host"}, "kernel", "gpu")
    all_ids = frozenset(row.component_id for row in _COMPONENTS)
    before = {
        name: selection.component_input_digests(tmp_path, _COMPONENTS, frozenset({name}), identity)
        for name in all_ids
    }
    integrity_before = selection.component_input_digests(tmp_path, _COMPONENTS, all_ids, identity)
    # When: One helper changes, actual native-builder imports also invalidate their consumers.
    expected = {"quality_tools", "python_triton", "python_jax", "python_iree"}
    if helper in {
        "coverage_core/coverage_artifacts.py",
        "coverage_execution/coverage_command_policy.py",
        "coverage_dotnet/coverage_dotnet.py",
        "coverage_dotnet/coverage_dotnet_model.py",
        "coverage_dotnet/coverage_dotnet_build.py",
        "coverage_dotnet/coverage_dotnet_build_inputs.py",
        "coverage_core/coverage_gate.py",
    }:
        expected |= {"rust_burn", "smoke_harness"}
    relative = _PREFIX + helper
    assert selection._consumers(relative, _COMPONENTS) == expected
    (tmp_path / relative).write_text("after")
    after = {
        name: selection.component_input_digests(tmp_path, _COMPONENTS, frozenset({name}), identity)
        for name in all_ids
    }
    # Then: Every real consumer changes; unrelated components keep their input identities.
    assert {name for name in before if before[name] != after[name]} == expected
    assert (
        selection.component_input_digests(tmp_path, _COMPONENTS, all_ids, identity)
        != integrity_before
    )
    assert selection._consumers(_PREFIX + "unknown_helper.py", _COMPONENTS) == all_ids


@pytest.mark.parametrize(
    "path,expected",
    (
        pytest.param(
            "tools/quality/tests/source_organization/test_source_audit_cpp.py",
            {"quality_tools"},
            id="quality-test",
        ),
        pytest.param(
            "spec/coverage/cpp-nonreportable-files.json", {"quality_tools"}, id="coverage-rule"
        ),
        pytest.param(
            "src/cpp/hip/source/runner/main.cpp",
            {"cpp_hip", "quality_tools", "smoke_harness"},
            id="cpp-engine",
        ),
    ),
)
def test_should_keep_existing_owners_when_source_is_outside_the_python_quality_root(
    path: str, expected: set[str]
) -> None:
    # Given: registered Python producers alongside non-Python family and verifier owners.
    # When: a file is not beneath the declared tools/quality/src producer source root.
    observed = selection._consumers(path, _COMPONENTS)
    # Then: the Python source-root union does not broaden unrelated input ownership.
    assert observed == expected


def test_should_not_invent_python_owners_when_only_non_python_components_are_registered() -> None:
    # Given: a verifier leaf and native consumers without any registered Python producer.
    components = tuple(row for row in _COMPONENTS if row.path.parts[:2] != ("src", "python"))
    # When: ordinary ownership is resolved through the same source-root union.
    observed = selection._consumers(_PREFIX + "coverage_core/coverage_gate.py", components)
    # Then: the real native/verifier owners remain exact; no hard-coded engine is added.
    assert observed == {"quality_tools", "rust_burn", "smoke_harness"}
