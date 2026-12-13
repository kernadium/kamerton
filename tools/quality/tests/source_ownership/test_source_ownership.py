"""BDD controls for the coverage source-owner denominator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality.source_ownership.source_ownership import (
    CPP_MULTI_ENGINE_ROOTS,
    SourceOwnershipEntry,
    SourceOwnershipError,
    load_source_ownership,
    owner_for_path,
)

from tools.quality.tests.source_organization.source_budget_test_support import write_owner_registry

_SHARED_ROOT_COUNT = 3
_CANONICAL_ROOT_COUNT = 8
_DOTNET_ROOT_COUNT, _DOTNET_MULTI_ENGINE_ROOT_COUNT = 11, 20


def _shared_entries() -> list[dict[str, str]]:
    return [
        {"owner": "shared", "path": "tools/quality/src/kamerton_quality"},
        {"owner": "shared", "path": "tools/test-harness/src/kamerton_benchmark"},
        {"owner": "shared", "path": "tools/test-harness/src/kamerton_smoke"},
    ]


def _canonical_entries() -> list[dict[str, str]]:
    return [
        {"owner": "shared", "path": "canonical-reference/src/kamerton_canonical"},
        {"owner": "shared", "path": "src/rust/contracts/src"},
        {"owner": "shared", "path": "src/rust/cryptography/src"},
        {"owner": "shared", "path": "src/rust/educational/src"},
        {"owner": "shared", "path": "src/rust/tensorpack/src"},
        *_shared_entries(),
    ]


def _dotnet_entries() -> list[dict[str, str]]:
    return sorted(
        [
            *_canonical_entries(),
            {"owner": "shared", "path": "src/dotnet/Kamerton.Contracts"},
            *(
                {"owner": "engine:dotnet_educational", "path": f"src/dotnet/Kamerton.{name}"}
                for name in ("Educational", "Educational.Runner")
            ),
        ],
        key=lambda entry: entry["path"],
    )


def _dotnet_multi_engine_entries() -> list[dict[str, str]]:
    shared = (
        "Contracts",
        "DataTypes",
        "Diagnostics",
        "OptimizerSupport",
        "RandomNumberGeneration",
        "RunnerSupport",
        "SnapshotArtifacts",
        "TensorPack",
    )
    engines = ("Educational", "Educational.Runner", "Optimized", "Optimized.Runner")
    return sorted(
        [
            *_canonical_entries(),
            *({"owner": "shared", "path": f"src/dotnet/Kamerton.{name}"} for name in shared),
            *(
                {
                    "owner": f"engine:dotnet_{name.split('.')[0].lower()}",
                    "path": f"src/dotnet/Kamerton.{name}",
                }
                for name in engines
            ),
        ],
        key=lambda entry: entry["path"],
    )


def test_should_load_three_shared_roots_when_marker_is_absent(tmp_path: Path) -> None:
    # Given: An ownership registry containing all three required shared-tool roots.
    registry = tmp_path / "spec/ownership.json"
    write_owner_registry(
        registry,
        _shared_entries(),
    )

    # When: Source-ownership entries are loaded and resolved.
    entries = load_source_ownership(registry)

    # Then: All roots load and quality-tool sources resolve to shared ownership.
    assert len(entries) == _SHARED_ROOT_COUNT
    assert (
        owner_for_path("tools/quality/src/kamerton_quality/source_audit/source_audit.py", entries)
        == "shared"
    )


def test_should_require_rust_shared_roots_when_canonical_marker_is_present(
    tmp_path: Path,
) -> None:
    # Given: A canonical-stage marker and every canonical plus pre-engine Rust shared root.
    registry = tmp_path / "spec/ownership.json"
    (tmp_path / "canonical-reference-status.json").write_text("{}", encoding="utf-8")
    write_owner_registry(registry, _canonical_entries())
    # When: Canonical-stage source ownership is loaded.
    entries = load_source_ownership(registry)
    # Then: The canonical root is included and resolves to shared ownership.
    assert len(entries) == _CANONICAL_ROOT_COUNT
    assert (
        owner_for_path(
            "canonical-reference/src/kamerton_canonical/random_number_generation/stream.py",
            entries,
        )
        == "shared"
    )


def test_should_reject_missing_root_when_maintained_source_is_unowned(tmp_path: Path) -> None:
    # Given: an actual maintained tool source without a declared owner.
    registry = tmp_path / "spec/ownership.json"
    write_owner_registry(
        registry,
        [{"owner": "shared", "path": "tools/quality/src/kamerton_quality"}],
    )

    source = tmp_path / "tools/test-harness/src/kamerton_benchmark/source.py"
    source.parent.mkdir(parents=True)
    source.write_text("value_name = 1\n")

    # When: current ownership resolves every actual retained tool source.
    def operation() -> object:
        return load_source_ownership(registry)

    # Then: Validation rejects the incomplete required-root set.
    with pytest.raises(SourceOwnershipError, match="OWN104"):
        operation()


def test_should_admit_shared_extension_when_registered_engine_owners_are_preserved(
    tmp_path: Path,
) -> None:
    # Given: A new shared unit that neither replaces nor shadows existing engine ownership.
    registry = tmp_path / "spec/ownership.json"
    entries = [*_dotnet_entries(), {"owner": "shared", "path": "src/dotnet/NewSharedUnit"}]
    write_owner_registry(registry, sorted(entries, key=lambda entry: entry["path"]))
    # When: Ownership is checked against the actual source tree, not a frozen root roster.
    loaded = load_source_ownership(registry, ("dotnet_educational",))
    # Then: The declared shared unit is admitted without weakening existing engine checks.
    assert owner_for_path("src/dotnet/NewSharedUnit/fixture.cs", loaded) == "shared"


def test_should_reject_unregistered_engine_when_owner_is_loaded(tmp_path: Path) -> None:
    # Given: An ownership entry naming an engine outside the active registry.
    registry = tmp_path / "spec/ownership.json"
    write_owner_registry(
        registry,
        [{"owner": "engine:future", "path": "src/future"}],
    )

    # When: Source ownership is loaded against the active engine identities.
    def operation() -> object:
        return load_source_ownership(registry, ("current",))

    # Then: Validation rejects the unregistered engine owner.
    with pytest.raises(SourceOwnershipError, match="OWN102"):
        operation()


def test_should_reject_unclassified_source_when_owner_is_resolved() -> None:
    # Given: A source-ownership table with no prefix covering a future engine path.
    entries = (SourceOwnershipEntry("tools/quality/src", "shared"),)

    # When: Ownership resolution evaluates the unclassified source path.
    def operation() -> str:
        return owner_for_path("src/future/engine.py", entries)

    # Then: Resolution rejects the path without an owning root.
    with pytest.raises(SourceOwnershipError, match="OWN105"):
        operation()


@pytest.mark.parametrize(
    "path",
    ["/absolute", "src/../future", "src\\future", "src//future"],
    ids=["absolute", "traversal", "backslash", "noncanonical"],
)
def test_should_reject_noncanonical_path_when_registry_is_loaded(tmp_path: Path, path: str) -> None:
    # Given: An ownership registry containing one noncanonical path form.
    registry = tmp_path / "spec/ownership.json"
    write_owner_registry(registry, [{"owner": "shared", "path": path}], materialize_sources=False)

    # When: Source-ownership loading validates the path.
    def operation() -> object:
        return load_source_ownership(registry, ("future",))

    # Then: Validation rejects the noncanonical ownership path.
    with pytest.raises(SourceOwnershipError, match="OWN101"):
        operation()


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate-key",
        "invalid-json",
        "missing-file",
        "top-shape",
        "entries-shape",
        "extra-field",
        "revision",
    ],
    ids=[
        "duplicate-key",
        "invalid-json",
        "missing-file",
        "top-shape",
        "entries-shape",
        "extra-field",
        "revision",
    ],
)
def test_should_reject_ambiguous_shape_when_ownership_is_loaded(
    tmp_path: Path, mutation: str
) -> None:
    # Given: An ownership document with one malformed or ambiguous top-level shape.
    registry = tmp_path / "spec/ownership.json"
    registry.parent.mkdir()
    serialized = json.dumps(
        {
            "entries": _shared_entries(),
            "ownership_model": "longest_prefix",
            "revision": 1,
        }
    )
    if mutation == "duplicate-key":
        serialized = serialized.replace('"revision": 1', '"revision": 1, "revision": 1')
    elif mutation == "invalid-json":
        serialized = "{"
    elif mutation == "top-shape":
        serialized = "[]"
    else:
        document = json.loads(serialized)
        if mutation == "entries-shape":
            document["entries"] = {}
        elif mutation == "extra-field":
            document["extra"] = True
        else:
            document["revision"] = 2
        serialized = json.dumps(document)
    if mutation != "missing-file":
        registry.write_text(serialized, encoding="utf-8")

    # When: Source-ownership loading parses and validates the document.
    def operation() -> object:
        return load_source_ownership(registry)

    # Then: Validation rejects the malformed registry shape.
    with pytest.raises(SourceOwnershipError, match="OWN101"):
        operation()


@pytest.mark.parametrize(
    "mutation",
    ["unsorted", "duplicate"],
    ids=["unsorted", "duplicate"],
)
def test_should_reject_ambiguous_entries_when_ownership_is_loaded(
    tmp_path: Path, mutation: str
) -> None:
    # Given: An ownership registry with duplicate or unsorted entries.
    registry = tmp_path / "spec/ownership.json"
    entries = _shared_entries()
    if mutation == "unsorted":
        entries.reverse()
    else:
        entries[1] = entries[0]
    write_owner_registry(registry, entries)

    # When: Source-ownership loading validates entry ordering and uniqueness.
    def operation() -> object:
        return load_source_ownership(registry)

    # Then: Validation rejects the ambiguous entry sequence.
    with pytest.raises(SourceOwnershipError, match="OWN103"):
        operation()


def test_should_accept_exact_roots_when_dotnet_engine_is_registered(tmp_path: Path) -> None:
    # Given: A canonical-stage registry with the exact .NET ownership roots.
    registry = tmp_path / "spec/ownership.json"
    (tmp_path / "canonical-reference-status.json").write_text("{}", encoding="utf-8")
    write_owner_registry(registry, _dotnet_entries())

    # When: Source ownership is loaded for the registered .NET engine.
    entries = load_source_ownership(registry, ("dotnet_educational",))

    # Then: All ten roots load and educational sources resolve to the engine.
    assert len(entries) == _DOTNET_ROOT_COUNT
    assert (
        owner_for_path("src/dotnet/Kamerton.Educational/Engine.cs", entries)
        == "engine:dotnet_educational"
    )


def test_should_replace_dotnet_roots_when_optimized_engine_is_registered(
    tmp_path: Path,
) -> None:
    # Given: the exact eleven-root .NET inventory, including both new shared packages.
    registry = tmp_path / "spec/ownership.json"
    (tmp_path / "canonical-reference-status.json").write_text("{}", encoding="utf-8")
    write_owner_registry(registry, _dotnet_multi_engine_entries())

    # When: both .NET engines activate the multi-engine ownership profile.
    entries = load_source_ownership(registry, ("dotnet_educational", "dotnet_optimized"))

    # Then: all replacement roots load with optimized source solely engine-owned.
    assert len(entries) == _DOTNET_MULTI_ENGINE_ROOT_COUNT
    assert (
        owner_for_path("src/dotnet/Kamerton.Optimized/Engine.cs", entries)
        == "engine:dotnet_optimized"
    )
    assert (
        owner_for_path("src/dotnet/Kamerton.SnapshotArtifacts/SnapshotJson.cs", entries) == "shared"
    )


def test_should_reject_unregistered_owner_when_optimized_engine_is_absent(tmp_path: Path) -> None:
    # Given: optimized ownership while only educational is registered.
    registry = tmp_path / "spec/ownership.json"
    (tmp_path / "canonical-reference-status.json").write_text("{}", encoding="utf-8")
    entries = _dotnet_multi_engine_entries()
    write_owner_registry(registry, entries)

    # When: pre-activation source ownership is loaded.
    def operation() -> object:
        return load_source_ownership(registry, ("dotnet_educational",))

    # Then: an unregistered engine cannot acquire ownership through a shared layout.
    with pytest.raises(SourceOwnershipError, match="OWN102"):
        operation()


def test_should_share_extracted_cpp_roots_when_both_engines_are_registered(tmp_path: Path) -> None:
    # Given: The exact approved package ownership, with disjoint engine roots.
    registry = tmp_path / "spec/ownership.json"
    (tmp_path / "canonical-reference-status.json").write_text("{}", encoding="utf-8")
    entries = _canonical_entries() + [
        {"owner": owner, "path": root} for root, owner in CPP_MULTI_ENGINE_ROOTS
    ]
    write_owner_registry(registry, sorted(entries, key=lambda entry: entry["path"]))

    # When: Both engine identities select the multi-engine ownership profile.
    loaded = load_source_ownership(registry, ("cpp_hip", "cpp_kokkos"))

    # Then: The extracted packages have one shared owner, not duplicate engine owners.
    assert len(loaded) == len(_canonical_entries()) + len(CPP_MULTI_ENGINE_ROOTS)
    assert owner_for_path("src/cpp/configuration/source/configuration.cpp", loaded) == "shared"
    assert owner_for_path("src/cpp/hip/source/runner/process.cpp", loaded) == "engine:cpp_hip"
    assert owner_for_path("src/cpp/kokkos/source/runner/report.cpp", loaded) == "engine:cpp_kokkos"


@pytest.mark.parametrize(
    "engine_ids",
    [
        pytest.param(("cpp_hip",), id="hip-only"),
        pytest.param(("cpp_kokkos",), id="kokkos-only"),
    ],
)
def test_should_reject_cross_engine_owners_when_only_one_cpp_engine_is_registered(
    tmp_path: Path, engine_ids: tuple[str, ...]
) -> None:
    # Given: both C++ engine owner declarations while only one engine is registered.
    registry = tmp_path / "spec/ownership.json"
    (tmp_path / "canonical-reference-status.json").write_text("{}", encoding="utf-8")
    entries = _canonical_entries() + [
        {"owner": owner, "path": root} for root, owner in CPP_MULTI_ENGINE_ROOTS
    ]
    write_owner_registry(registry, sorted(entries, key=lambda entry: entry["path"]))

    # When: Source ownership loads the incomplete prospective composition.
    def operation() -> object:
        return load_source_ownership(registry, engine_ids)

    # Then: shared extraction cannot give an unregistered engine ownership.
    with pytest.raises(SourceOwnershipError, match="OWN102"):
        operation()


def test_should_transfer_only_educational_root_when_rust_engine_is_registered(
    tmp_path: Path,
) -> None:
    # Given: canonical roots and the selected four-crate educational ownership.
    registry = tmp_path / "spec/ownership.json"
    (tmp_path / "canonical-reference-status.json").write_text("{}", encoding="utf-8")
    entries = _canonical_entries()
    educational = next(entry for entry in entries if entry["path"] == "src/rust/educational/src")
    educational["owner"] = "engine:rust_educational"
    entries.sort(key=lambda entry: entry["path"])
    write_owner_registry(registry, entries)

    # When: rust_educational activates the Rust educational engine identity
    loaded = load_source_ownership(registry, ("rust_educational",))

    # Then: only its educational source denominator changes owner
    assert owner_for_path("src/rust/educational/src/lib.rs", loaded) == "engine:rust_educational"
    assert owner_for_path("src/rust/contracts/src/lib.rs", loaded) == "shared"
    with pytest.raises(SourceOwnershipError, match="OWN105"):
        owner_for_path("src/rust/runner_support/src/retained_cas.rs", loaded)


@pytest.mark.parametrize(
    "mutation",
    ["missing-root", "wrong-owner", "shadowed-root"],
    ids=["missing-root", "wrong-owner", "shadowed-root"],
)
def test_should_reject_root_drift_when_dotnet_engine_is_registered(
    tmp_path: Path, mutation: str
) -> None:
    # Given: A registered .NET ownership table with a missing, changed, or shadowed owner.
    registry = tmp_path / "spec/ownership.json"
    (tmp_path / "canonical-reference-status.json").write_text("{}", encoding="utf-8")
    entries = _dotnet_entries()
    if mutation == "missing-root":
        entries.pop(1)
    elif mutation == "wrong-owner":
        entries[1]["owner"] = "engine:dotnet_educational"
    else:
        entries.append({"owner": "shared", "path": "src/dotnet/Kamerton.Educational/Nested"})
        entries.sort(key=lambda entry: entry["path"])
    write_owner_registry(registry, entries)

    # When: Source-ownership loading validates the .NET root set.
    def operation() -> object:
        return load_source_ownership(registry, ("dotnet_educational",))

    # Then: Validation rejects the drifted registered-engine roots.
    with pytest.raises(SourceOwnershipError, match="OWN104"):
        operation()
