"""Exact verification inventories bind checkers, not unrelated native collection inputs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality.coverage_evidence import coverage_part_replay as replay
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_registry import (
    QualityComponent,
    RegistryError,
    validate_quality_registry,
)
from kamerton_quality.language_verification import model

from tools.quality.tests.development.development_support import (
    PYTHON_ENGINE_COMPONENTS,
)
from tools.quality.tests.development.development_support import (
    REPOSITORY_ROOT as _ROOT,
)
from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_git as _git,
)
from tools.quality.tests.native_toolchains.fixture_host_support import (
    stage_fixture_git,
)

_PREFIX = "tools/quality/src/kamerton_quality/"
_METADATA = tuple(
    _PREFIX + name
    for name in (
        "coverage_execution/coverage_execution.py",
        "coverage_evidence/coverage_evidence.py",
    )
)
_SOURCES = {
    "dotnet": (
        "src/dotnet/Kamerton.Educational/Runner/Training/EducationalTrainingState.TrainStep.cs"
    ),
    "julia": "src/julia/Kamerton/src/configuration.jl",
}
_UNKNOWN = (
    _PREFIX + "coverage_execution_extra.py",
    _PREFIX + "coverage_evidence_extra.py",
)
_GLOBAL = (
    *_UNKNOWN,
    "spec/source-ownership.json",
    "spec/coverage/dotnet-nonreportable-files.json",
    "spec/coverage/julia-nonreportable-files.json",
    "spec/quality-gates.json",
    "global.json",
)
_IDENTITY = selection.RuntimeIdentity(
    "sha256:" + "1" * 64, {"python": "observed"}, "kernel", "driver"
)


@pytest.fixture
def components() -> tuple[QualityComponent, ...]:
    return validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)


def test_should_bind_exact_julia_owner_when_live_component_registry_is_loaded(
    components: tuple[QualityComponent, ...],
) -> None:
    # Given: the live registry and a foreign row borrowing the former Julia prefix.
    julia = next(row for row in components if row.component_id == "julia")
    foreign = replace(julia, component_id="julia_unregistered")
    # When: ordinary verification groups its live rows and replay resolves the collector owner.
    language = next(row for row in model.languages(components) if row.language_id == "julia")
    owners = replay.part_owners("julia", (*components, foreign))
    # Then: both agree on one exact owner, and selecting a prefix alone has no authority.
    assert language.component_ids == owners == {"julia"}
    assert replay.part_owners("julia", (foreign,)) == frozenset()
    with pytest.raises(RegistryError, match="no language grouping"):
        model.language_for(foreign)


@pytest.fixture
def git_roots(tmp_path: Path) -> tuple[Path, Path, str]:
    original = tmp_path / "original"
    original.mkdir()
    tracked = frozenset(_git(_ROOT, "ls-files", "-z").split("\0"))
    for relative in (*_METADATA, *_SOURCES.values(), *_GLOBAL):
        target = original / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        actual = _ROOT / relative
        if relative in _UNKNOWN:
            assert relative not in tracked and not actual.exists()
            content = b"unknown input\n"
        else:
            assert relative in tracked and actual.is_file() and not actual.is_symlink(), relative
            assert actual.resolve() == actual, relative
            content = actual.read_bytes()
        target.write_bytes(content)
    _git(original, "init", "--quiet")
    stage_fixture_git(original)
    _git(original, "add", ".")
    _git(
        original,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "original",
    )
    current = tmp_path / "current"
    _git(tmp_path, "clone", "--quiet", str(original), str(current))
    stage_fixture_git(current)
    return original, current, _git(original, "rev-parse", "HEAD")


def _vectors(
    root: Path,
    components: tuple[QualityComponent, ...],
    identity: selection.RuntimeIdentity = _IDENTITY,
) -> dict[str, dict[str, str]]:
    scopes = {name: replay.part_owners(name, components) for name in ("dotnet", "julia")}
    scopes.update(
        quality=frozenset({"quality_tools"}),
        integrity=frozenset(row.component_id for row in components),
    )
    return {
        name: dict(selection.component_input_digests(root, components, owners, identity))
        for name, owners in scopes.items()
    }


@pytest.mark.parametrize(
    "changed", ((_METADATA[0],), (_METADATA[1],), _METADATA), ids=("benchmark", "quality", "both")
)
def test_should_recompute_verification_readsets_when_exact_inventory_metadata_changes(
    git_roots: tuple[Path, Path, str],
    components: tuple[QualityComponent, ...],
    changed: tuple[str, ...],
) -> None:
    # Given: Two real Git roots contain the actual inventory and native source bytes.
    original, current, baseline = git_roots
    assert _vectors(original, components) == _vectors(current, components)
    # When: Inventory-only edits are compared by freshly reading BOTH Git source roots.
    for relative in changed:
        target = current / relative
        target.write_bytes(target.read_bytes() + b"\n# changed verification inventory\n")
    before, after = _vectors(original, components), _vectors(current, components)
    selected = selection.select_components(
        current,
        components,
        dict.fromkeys((row.component_id for row in components), baseline),
        (_IDENTITY, _IDENTITY),
    )
    # Then: The same all-owner readset used by integrity and quality bind every edit, and the
    # Python producers that read the whole quality source root rerun with verification.
    assert {name for name in before if before[name] != after[name]} == {"quality", "integrity"}
    for relative in changed:
        assert before["integrity"][relative] != after["integrity"][relative]
        assert before["quality"][relative] != after["quality"][relative]
        assert relative not in after["dotnet"] and relative not in after["julia"]
    assert (
        selected.run == {"quality_tools", *PYTHON_ENGINE_COMPONENTS, "python_pytorch"}
        and not selected.requires_full
    )
    assert selected.kept == dict.fromkeys(
        (row.component_id for row in components if row.component_id not in selected.run), baseline
    )


@pytest.mark.parametrize("family", ("dotnet", "julia"), ids=("dotnet-source", "julia-source"))
def test_should_invalidate_native_collection_when_actual_family_source_bytes_change(
    git_roots: tuple[Path, Path, str],
    components: tuple[QualityComponent, ...],
    family: str,
) -> None:
    # Given: Actual .NET and Julia production files have unchanged collector readsets.
    original, current, baseline = git_roots
    relative = _SOURCES[family]
    target = current / relative
    # When: One real tracked production file changes, not just inventory metadata.
    comment = b"//" if family == "dotnet" else b"#"
    target.write_bytes(target.read_bytes() + b"\n" + comment + b" changed source bytes\n")
    before, after = _vectors(original, components), _vectors(current, components)
    selected = selection.select_components(
        current,
        components,
        dict.fromkeys((row.component_id for row in components), baseline),
        (_IDENTITY, _IDENTITY),
    )
    # Then: Its complete native family and verification rerun; the other family stays equal.
    assert {name for name in before if before[name] != after[name]} == {
        family,
        "quality",
        "integrity",
    }
    assert before[family][relative] != after[family][relative]
    assert selected.run == replay.part_owners(family, components) | {
        "canonical_reference",
        "quality_tools",
        "smoke_harness",
    }


@pytest.mark.parametrize(
    "relative",
    _GLOBAL,
    ids=(
        "benchmark-neighbor",
        "quality-neighbor",
        "ownership",
        "dotnet-denominator",
        "julia-denominator",
        "registry",
        "toolchain",
    ),
)
def test_should_keep_global_readsets_when_neighbor_policy_or_denominator_input_changes(
    git_roots: tuple[Path, Path, str],
    components: tuple[QualityComponent, ...],
    relative: str,
) -> None:
    # Given: Unknown neighboring helpers and real ownership/denominator policy remain shared.
    original, current, baseline = git_roots
    target = current / relative
    # When: A tracked shared input changes and both readsets are recomputed without filtering.
    target.write_bytes(target.read_bytes() + b"\nchanged shared bytes\n")
    before, after = _vectors(original, components), _vectors(current, components)
    selected = selection.select_components(
        current,
        components,
        dict.fromkeys((row.component_id for row in components), baseline),
        (_IDENTITY, _IDENTITY),
    )
    # Then: coverage denominator metadata selects its actual tool owner, not ordinary engines.
    if relative.startswith("spec/coverage/"):
        assert {name for name in before if before[name] != after[name]} == {"quality", "integrity"}
        assert selected.run == {"quality_tools"}
        assert selected.kept == dict.fromkeys(
            (row.component_id for row in components if row.component_id != "quality_tools"),
            baseline,
        )
    else:
        assert all(before[name] != after[name] for name in before)
        assert selected.run == {row.component_id for row in components} and not selected.kept


def test_should_refuse_runtime_reuse_when_shared_observed_toolchain_changes(
    git_roots: tuple[Path, Path, str], components: tuple[QualityComponent, ...]
) -> None:
    # Given: Both Git roots retain identical bytes but observed shared tool identity changes.
    original, current, baseline = git_roots
    changed = replace(_IDENTITY, tool_versions={"python": "changed observed host"})
    # When: Existing runtime-aware vectors and ordinary selection authenticate that change.
    before, after = _vectors(original, components), _vectors(current, components, changed)
    selected = selection.select_components(
        current,
        components,
        dict.fromkeys((row.component_id for row in components), baseline),
        (_IDENTITY, changed),
    )
    # Then: Runtime identity remains bound to all vectors and mandates the full refusal path.
    assert all(before[name]["runtime"] != after[name]["runtime"] for name in before)
    assert selected.run == {row.component_id for row in components} and selected.requires_full
