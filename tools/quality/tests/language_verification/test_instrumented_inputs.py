"""Instrumented input closure shares selection logic without relabeling ordinary baselines."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core.coverage_gate import canonical_json_bytes
from kamerton_quality.coverage_evidence import coverage_part_replay
from kamerton_quality.development import development_selection
from kamerton_quality.gate_registry import load_json_object, validate_quality_registry

from tools.quality.tests.coverage_evidence.test_coverage_part_reuse import (
    _COMPONENTS,
    _IDENTITY,
    source_repository,
)
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_git

__all__ = ["source_repository"]


@pytest.mark.parametrize(
    "relative",
    (
        pytest.param(
            "canonical-reference/src/kamerton_canonical/value.py", id="canonical-all-consumers"
        ),
        pytest.param("src/rust/burn/engine.rs", id="rust-and-real-shared-tooling"),
        pytest.param(
            "src/mojo/tests/max_gpu/compiled/fixture.py", id="mojo-compiled-tooling-cross-read"
        ),
        pytest.param(
            "tools/quality/tests/source_organization/test_mojo_source_inputs.py",
            id="mojo-source-audit-cross-read",
        ),
    ),
)
def test_should_select_exact_language_consumers_when_real_shared_or_family_bytes_change(
    source_repository: Path, relative: str
) -> None:
    # Given: Every actual registered component refers to the same real clean fixture commit.
    root = Path(__file__).resolve().parents[4]
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    baseline = fixture_git(source_repository, "rev-parse", "HEAD")
    baselines = dict.fromkeys((row.component_id for row in components), baseline)
    changed = source_repository / relative
    changed.parent.mkdir(parents=True, exist_ok=True)
    changed.write_text("changed actual consumer input\n")
    # When: The production selector reads the actual Git diff/new input under instrumented policy.
    selected = development_selection.select_components(
        source_repository, components, baselines, (_IDENTITY, _IDENTITY), instrumented=True
    )
    # Then: Shared inputs select all; src/ edits select shared suites and unrelated engines stay.
    if relative.startswith("canonical-reference/"):
        expected = set(baselines)
    elif relative.startswith("src/rust/"):
        expected = {name for name in baselines if name.startswith("rust_")} | {
            "canonical_reference",
            "quality_tools",
            "smoke_harness",
        }
    elif relative.startswith("src/mojo/"):
        expected = {"mojo", "canonical_reference", "quality_tools", "smoke_harness"}
    else:
        expected = {"mojo", "quality_tools", "smoke_harness"}
    assert selected.run == expected
    assert selected.kept == dict.fromkeys(baselines.keys() - expected, baseline)


@pytest.mark.parametrize(
    "change",
    (
        pytest.param("image", id="changed-container-fingerprint"),
        pytest.param("tool", id="changed-tool-fingerprint"),
        pytest.param("unknown", id="unknown-image-non-rpm-sdk"),
    ),
)
def test_should_select_all_languages_when_exact_environment_binding_changes_or_is_unknown(
    source_repository: Path, change: str
) -> None:
    # Given: Source is unchanged and every language has an original source baseline.
    root = Path(__file__).resolve().parents[4]
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    baseline = fixture_git(source_repository, "rev-parse", "HEAD")
    identity = (
        replace(_IDENTITY, environment_fingerprint="sha256:" + "2" * 64)
        if change == "image"
        else replace(_IDENTITY, tool_versions={"python": "different"})
        if change == "tool"
        else replace(_IDENTITY, unbound_inputs=("private SDK bytes not bound",))
    )
    # When: Actual identity comparison, not a supplied pass label, decides eligibility.
    selected = development_selection.select_components(
        source_repository,
        components,
        dict.fromkeys((row.component_id for row in components), baseline),
        (_IDENTITY, identity),
        instrumented=True,
    )
    # Then: No language retains a pass across a changed/unknown image or toolchain.
    assert selected.run == {row.component_id for row in components}
    assert selected.requires_full and not selected.kept


def test_should_select_instrumented_languages_when_closed_child_policy_changes(
    source_repository: Path,
) -> None:
    # Given: An actual clean fixture baseline and unchanged command/runtime identities.
    owners = frozenset({"dotnet_educational"})
    baseline = fixture_git(source_repository, "rev-parse", "HEAD")
    baselines = dict.fromkeys((row.component_id for row in _COMPONENTS), baseline)
    before = coverage_part_replay.collector_inputs(
        source_repository, _COMPONENTS, owners, _IDENTITY
    )
    policy_path = source_repository / "spec/decisions/COV-001.json"
    policy = load_json_object(policy_path)
    execution = cast(dict[str, object], policy["execution"])
    environment = cast(dict[str, object], execution["environment"])
    native = cast(dict[str, object], environment["rust_coverage_child"])
    exact = cast(dict[str, object], native["authenticated_local_values"])
    exact["CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER"] = (
        "planted different native linker selection"
    )
    policy_path.write_bytes(canonical_json_bytes(policy))
    # When: The existing shared selector uses its explicit instrumented context.
    after = coverage_part_replay.collector_inputs(source_repository, _COMPONENTS, owners, _IDENTITY)
    selected = development_selection.select_components(
        source_repository, _COMPONENTS, baselines, (_IDENTITY, _IDENTITY), instrumented=True
    )
    ordinary = development_selection.select_components(
        source_repository, _COMPONENTS, baselines, (_IDENTITY, _IDENTITY)
    )
    # Then: Collector proofs invalidate, while old ordinary-only baseline meaning is unchanged.
    assert before["collector_policy_sha256"] != after["collector_policy_sha256"]
    assert selected.run == {row.component_id for row in _COMPONENTS}
    assert ordinary.run == {"quality_tools"}


def test_should_keep_unrelated_language_when_only_an_engine_input_changes(
    source_repository: Path,
) -> None:
    # Given: Complete input digests from the same real fixture and observed runtime.
    owners = frozenset({"dotnet_educational"})
    baseline = fixture_git(source_repository, "rev-parse", "HEAD")
    baselines = dict.fromkeys((row.component_id for row in _COMPONENTS), baseline)
    before = coverage_part_replay.collector_inputs(
        source_repository, _COMPONENTS, owners, _IDENTITY
    )
    (source_repository / "src/rust/burn/engine.rs").write_text("changed Rust-only fixture input\n")
    # When: Selection and capture use the same instrumented consumer map.
    selected = development_selection.select_components(
        source_repository, _COMPONENTS, baselines, (_IDENTITY, _IDENTITY), instrumented=True
    )
    after = coverage_part_replay.collector_inputs(source_repository, _COMPONENTS, owners, _IDENTITY)
    # Then: A genuine earlier .NET baseline/input closure is retained, never relabeled as fresh.
    assert selected.run == {"rust_burn", "quality_tools"}
    assert selected.kept == {"dotnet_educational": baseline}
    assert before == after
