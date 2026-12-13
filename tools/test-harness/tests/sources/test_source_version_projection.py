"""New consumer projection and truthful formatter-edge controls, without native execution."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.jsonio import JsonObject, require_object
from kamerton_benchmark.runtime import source_binding
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_registry import APPROVED_BUDGETS, QualityComponent
from kamerton_smoke.input_ownership import input_consumers
from kamerton_smoke.source_inputs import SourceInputError, project_consumed_versions

from sources.test_benchmark_consumed_source import (
    _ENGINE,
    _INPUTS,
    _LAYOUT,
    _VERSION_PATH,
    _VERSIONS,
    declared_repository,
)
from sources.test_source_input_tree import _git, source_repository

__all__ = ["declared_repository", "source_repository"]


def _declaration(root: Path) -> JsonObject:
    return cast(JsonObject, json.loads((root / _LAYOUT).read_text())["consumed_inputs"][_ENGINE])


def _canonical(document: JsonObject) -> str:
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def test_should_project_only_interpreted_meanings_when_the_shared_carrier_contains_more_versions(
    declared_repository: Path,
) -> None:
    # Given: one neutral source resource and a consumer that does not interpret every core meaning.
    root = declared_repository
    layout = json.loads((root / _LAYOUT).read_text())
    declaration = layout["consumed_inputs"][_ENGINE]
    declaration["version_keys"]["spec_versions"] = ["numerics"]
    (root / _LAYOUT).write_text(json.dumps(layout))
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture explicit actual version subset")
    # When: both ordinary capture and a native metadata generator call the one pure projection.
    projected = project_consumed_versions(root, _INPUTS, declaration)
    binding = source_binding.capture_source_binding(root, _ENGINE)
    # Then: no unused .NET/global meaning is automatically added to the native/result interface.
    assert projected["spec_versions"] == {"numerics": "fixture_numerics_v1"}
    assert binding["spec_versions"] == projected["spec_versions"]
    assert set(projected) == set(source_binding.VERSION_FIELDS)


def test_should_use_original_projection_when_successor_source_changes_the_shared_resource_and_keys(
    declared_repository: Path,
) -> None:
    # Given: an original result bound to its exact resource, declaration and Git objects.
    root = declared_repository
    original = source_binding.capture_source_binding(root, _ENGINE)
    document = deepcopy(_VERSIONS)
    require_object(document["spec_versions"], "fixture meanings")["numerics"] = (
        "fixture_numerics_v2"
    )
    (root / _VERSION_PATH).write_text(_canonical(document))
    layout = json.loads((root / _LAYOUT).read_text())
    layout["consumed_inputs"][_ENGINE]["version_keys"]["protocol_versions"] = []
    (root / _LAYOUT).write_text(json.dumps(layout))
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture incompatible successor declaration")
    # When: hardware-free result replay resolves the original version blob and key projection.
    source_binding.verify_source_binding(
        root, root / "unused-current-declaration", _ENGINE, original
    )
    # Then: a successor never relabels the historical resource or silently filters old bindings.
    assert original["spec_versions"] == _VERSIONS["spec_versions"]
    assert original["protocol_versions"] == _VERSIONS["protocol_versions"]


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("missing-category", id="missing-category"),
        pytest.param("extra-category", id="unknown-category"),
        pytest.param("not-list", id="non-list-key-selection"),
        pytest.param("unsorted", id="unordered-keys"),
        pytest.param("duplicate", id="duplicate-keys"),
        pytest.param("unknown", id="unknown-meaning"),
        pytest.param("unconsumed", id="resource-outside-actual-inputs"),
    ],
)
def test_should_refuse_unbound_selection_when_the_consumer_declaration_is_not_exact(
    declared_repository: Path,
    fault: str,
) -> None:
    # Given: a source-owned complete resource and its exact input path set.
    root = declared_repository
    declaration = deepcopy(_declaration(root))
    keys = require_object(declaration["version_keys"], "fixture selected keys")
    paths: tuple[str, ...] = _INPUTS
    if fault == "missing-category":
        del keys["protocol_versions"]
    elif fault == "extra-category":
        keys["rules"] = []
    elif fault == "not-list":
        keys["spec_versions"] = "numerics"
    elif fault == "unsorted":
        keys["spec_versions"] = ["optimizer_state", "numerics"]
    elif fault == "duplicate":
        keys["spec_versions"] = ["numerics", "numerics"]
    elif fault == "unknown":
        keys["spec_versions"] = ["unknown_meaning"]
    else:
        paths = tuple(path for path in paths if path != _VERSION_PATH)
    # When: an incomplete, ambiguous or unbound projection is requested.
    # Then: the pure shared boundary refuses instead of inventing or copying map values.
    with pytest.raises(SourceInputError):
        project_consumed_versions(root, paths, declaration)


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("duplicate", id="duplicate-json-name"),
        pytest.param("whitespace", id="noncanonical-json"),
        pytest.param("missing", id="missing-core-category"),
        pytest.param("extra", id="unknown-core-category"),
        pytest.param("number", id="numeric-rule-revision"),
        pytest.param("digest", id="rule-hash-as-version"),
        pytest.param("upper-digest", id="uppercase-rule-hash-as-version"),
    ],
)
def test_should_refuse_nonsemantic_carriers_when_source_version_values_are_not_authenticatable(
    declared_repository: Path,
    fault: str,
) -> None:
    # Given: a source file in the declared closure, never a caller environment identity.
    root = declared_repository
    document = deepcopy(_VERSIONS)
    meanings = require_object(document["spec_versions"], "fixture meanings")
    if fault == "missing":
        del document["protocol_versions"]
    elif fault == "extra":
        document["rule_hashes"] = {}
    elif fault == "number":
        meanings["numerics"] = "4"
    elif fault in {"digest", "upper-digest"}:
        meanings["numerics"] = ("A" if fault == "upper-digest" else "a") * 64
    payload = _canonical(document)
    if fault == "duplicate":
        payload = payload.replace('"numerics":', '"numerics":"duplicate_v1","numerics":', 1)
    elif fault == "whitespace":
        payload += "\n"
    (root / _VERSION_PATH).write_text(payload)
    # When: a purported version resource carries a hash/revision, duplicate or unknown field.
    # Then: no rule fingerprint or noncanonical declaration becomes a semantic version.
    with pytest.raises(SourceInputError):
        project_consumed_versions(root, _INPUTS, _declaration(root))


def _components() -> tuple[QualityComponent, ...]:
    return tuple(
        QualityComponent(name, "compiled", Path(path), {}, APPROVED_BUDGETS)
        for name, path in (
            ("mojo", "src/mojo"),
            ("rust_educational", "src/rust"),
            ("rust_optimized", "src/rust/optimized"),
            ("rust_burn", "src/rust/burn"),
            ("rust_cubecl", "src/rust/cubecl"),
            ("julia", "src/julia/Kamerton"),
            ("dotnet_optimized", "src/dotnet/Kamerton.Optimized"),
            ("quality_tools", "tools/quality"),
            ("smoke_harness", "tools/test-harness"),
        )
    )


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("src/rust/Cargo.lock", id="resolved-workspace-lock"),
        pytest.param("src/rust/contracts/Cargo.toml", id="resolved-member-manifest"),
        pytest.param("src/rust/ryu-js-ffi/src/lib.rs", id="selected-formatter-source"),
        pytest.param(
            "vendor/cubecl-hip-sys-7.14.6085003/Cargo.toml", id="configured-path-patch-manifest"
        ),
    ],
)
def test_should_select_the_real_formatter_consumer_when_its_cargo_inputs_change(
    path: str,
) -> None:
    # Given: one pure owner function for selection and declaration checking.
    assert selection.input_consumers is source_binding.input_consumers is input_consumers
    components = _components()
    # When: an actual formatter lock, manifest, selected source or path-patch input changes.
    actual = selection._consumers(path, components)
    # Then: Mojo is retained as a true dependent without losing existing Rust/tool consumers.
    assert {"mojo", "rust_educational", "quality_tools", "smoke_harness"}.issubset(actual)


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("src/rust/optimized/src/lib.rs", id="unrelated-engine-source"),
        pytest.param("src/rust/ryu-js-ffi/tests/unread.rs", id="uncompiled-formatter-tests"),
        pytest.param("src/rust/unused/Cargo.toml", id="nonmember-manifest"),
    ],
)
def test_should_exclude_mojo_when_unrelated_rust_source_is_not_a_formatter_input(path: str) -> None:
    # Given: only the proved Cargo metadata/selected-source edge, not a whole-Rust union.
    # When: unrelated engine/test/nonmember source is selected.
    actual = input_consumers(path, _components())
    # Then: the existing Rust consumers remain without inventing a Mojo build dependency.
    assert "rust_educational" in actual
    assert "mojo" not in actual


@pytest.mark.parametrize(
    ("leaf", "rust_builder"),
    [
        ("coverage_core/coverage_artifacts.py", True),
        ("coverage_execution/coverage_command_policy.py", True),
        ("coverage_dotnet/coverage_dotnet.py", True),
        ("coverage_dotnet/coverage_dotnet_build.py", True),
        ("coverage_dotnet/coverage_dotnet_build_inputs.py", True),
        ("coverage_dotnet/coverage_dotnet_model.py", True),
        ("coverage_core/coverage_gate.py", True),
        ("coverage_core/coverage_source.py", True),
        ("gate_execution.py", True),
        ("coverage_rust/coverage_rust_environment.py", True),
        ("coverage_evidence/coverage_raw_reuse.py", True),
        ("coverage_evidence/coverage_raw_bindings.py", True),
        ("coverage_evidence/coverage_parts_annex.py", True),
        ("authority_stamps.py", True),
        ("checker_controls/checker_controls.py", False),
        ("coverage_execution/coverage_execution.py", False),
        ("coverage_evidence/coverage_retention_results.py", False),
    ],
    ids=[
        "coverage_core-coverage_artifacts.py-True",
        "coverage_execution-coverage_command_policy.py-True",
        "coverage_dotnet-coverage_dotnet.py-True",
        "coverage_dotnet-coverage_dotnet_build.py-True",
        "coverage_dotnet-coverage_dotnet_build_inputs.py-True",
        "coverage_dotnet-coverage_dotnet_model.py-True",
        "coverage_core-coverage_gate.py-True",
        "coverage_core-coverage_source.py-True",
        "gate_execution.py-True",
        "coverage_rust-coverage_rust_environment.py-True",
        "coverage_evidence-coverage_raw_reuse.py-True",
        "coverage_evidence-coverage_raw_bindings.py-True",
        "coverage_evidence-coverage_parts_annex.py-True",
        "authority_stamps.py-True",
        "checker_controls-checker_controls.py-False",
        "coverage_execution-coverage_execution.py-False",
        "coverage_evidence-coverage_retention_results.py-False",
    ],
)
def test_should_invalidate_real_builder_consumers_when_shared_quality_inputs_change(
    leaf: str, rust_builder: bool
) -> None:
    # Given: the same conservative owner map used by selection and exact source authentication.
    components = _components()
    path = "tools/quality/src/kamerton_quality/" + leaf
    # When: a retained builder import or an unrelated verification-only leaf changes.
    actual = input_consumers(path, components)
    # Then: all real Rust/tool consumers invalidate, without adding unrelated engine families.
    expected = {"quality_tools"}
    if rust_builder:
        expected.update(
            {"rust_educational", "rust_optimized", "rust_burn", "rust_cubecl", "smoke_harness"}
        )
    assert actual == expected
    assert selection._consumers(path, components) == actual
    assert "dotnet_optimized" not in actual
    assert "julia" not in actual
    assert "mojo" not in actual
