"""Rust source-census and nonreportable-manifest contract tests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.architecture_edges.architecture_edges_model import (
    ArchitectureEdgeError,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_rust_units import _shared_test_sources
from kamerton_quality.architecture_edges.architecture_edges_units import LayoutInput
from kamerton_quality.coverage_core import coverage_components, coverage_source
from kamerton_quality.coverage_rust import coverage_rust, coverage_rust_roots
from kamerton_quality.gate_registry import load_engine_ids
from kamerton_quality.registry_values import is_coverage_minimum
from kamerton_quality.source_ownership.source_ownership import (
    SourceOwnershipEntry,
    load_source_ownership,
)

from tools.quality.tests.rust_inputs.rust_shared_layout_fixture import _fixture, _layout

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _live_census() -> coverage_rust.RustCoverageCensus:
    engines = load_engine_ids(_REPOSITORY_ROOT / "spec/engines.json")
    ownership = load_source_ownership(_REPOSITORY_ROOT / "spec/source-ownership.json", engines)
    return coverage_rust.build_rust_census(_REPOSITORY_ROOT, ownership)


def test_should_separate_rust_censuses_when_live_tree_is_scanned() -> None:
    # Given: the complete Rust family and its authenticated source-only module manifest
    # When: the Rust source census is built
    census = _live_census()
    # Then: every source has one role and its manifest-derived reportable projection is explicit
    family = _REPOSITORY_ROOT / "src/rust"
    physical: set[str] = set()
    for directory, directories, filenames in family.walk():
        if directory == family:
            directories[:] = [name for name in directories if name != "target"]
        physical.update(
            (directory / name).relative_to(_REPOSITORY_ROOT).as_posix()
            for name in filenames
            if name.endswith(".rs")
        )
    cov = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_text())
    pattern = cov["denominator"]["rust"]["standalone_test_path_regex"].replace("\\\\", "\\")
    assert pattern == coverage_rust.RUST_STANDALONE_TEST_PATTERN, "COV-001 test classification"
    expected_tests = {
        path for path in physical if re.search(pattern, path.removeprefix("src/rust/"))
    }
    manifest = json.loads((_REPOSITORY_ROOT / coverage_rust.RUST_NONREPORTABLE_PATH).read_text())
    absent = {row["path"] for row in manifest["files"]}
    production = {row.path for row in census.production}
    reportable = {row.path for row in census.reportable}
    tests = {row.path for row in census.tests}
    assert physical and production and reportable and tests
    assert tests == expected_tests
    assert production == physical - expected_tests
    assert {row.path for row in census.nonreportable} == absent
    assert absent <= production
    assert reportable == production - absent
    assert len(census.production) == len(census.reportable) + len(census.nonreportable)
    assert len(census.production) + len(census.tests) == len(physical)


def test_should_admit_declared_rust_roots_when_census_ignores_cargo_target(
    tmp_path: Path,
) -> None:
    # Given: one crate source, one conventional integration test, and generated target Rust
    for root in coverage_rust.RUST_PRODUCTION_ROOTS:
        (tmp_path / root).mkdir(parents=True)
    source = tmp_path / "src/rust/contracts/src/lib.rs"
    integration = tmp_path / "src/rust/contracts/tests/integration.rs"
    generated = tmp_path / "src/rust/target/generated/tests.rs"
    for path in (source, integration, generated):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("pub fn value() {}\n")
    manifest = tmp_path / coverage_rust.RUST_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"files":[],"revision":1}\n')
    ownership = (SourceOwnershipEntry("src/rust/contracts/src", "shared"),)
    # When: the family census is built
    census = coverage_rust.build_rust_census(tmp_path, ownership)
    # Then: Cargo output is outside the denominator and the exact test root is classified
    assert tuple(item.path for item in census.production) == ("src/rust/contracts/src/lib.rs",)
    assert tuple(item.path for item in census.tests) == ("src/rust/contracts/tests/integration.rs",)


def test_should_measure_shared_formatter_bridge_when_rust_census_is_built(tmp_path: Path) -> None:
    # Given: an explicitly declared shared formatter, not an ambient workspace discovery.
    layout = _layout()
    cast(list[dict[str, object]], layout["crates"]).append(
        {
            "crate_name": "kamerton-ryu-js-ffi",
            "manifest_path": "src/rust/ryu-js-ffi/Cargo.toml",
            "production_root": "src/rust/ryu-js-ffi/src",
            "owner": "shared",
        }
    )
    (tmp_path / "spec").mkdir()
    (tmp_path / "spec/rust-package-layout.json").write_text(json.dumps(layout))
    for root in (*coverage_rust_roots.RUST_EDUCATIONAL_PRODUCTION_ROOTS, "src/rust/ryu-js-ffi/src"):
        (tmp_path / root).mkdir(parents=True)
    members = sorted((*coverage_rust_roots.RUST_EDUCATIONAL_CRATES, "ryu-js-ffi"))
    (tmp_path / "src/rust/Cargo.toml").write_text(
        "[workspace]\nmembers=" + json.dumps(members) + "\n"
    )
    source = tmp_path / "src/rust/ryu-js-ffi/src/lib.rs"
    source.write_text("pub fn format_status() -> u32 { 0 }\n")
    manifest = tmp_path / coverage_rust.RUST_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"files":[],"revision":1}\n')
    ownership = (SourceOwnershipEntry("src/rust/ryu-js-ffi/src", "shared"),)
    # When: the complete Rust family is classified
    census = coverage_rust.build_rust_census(tmp_path, ownership)
    # Then: the bridge contributes measured shared units, never an exclusion or engine vote
    assert census.production == census.reportable
    assert census.nonreportable == ()
    assert tuple((item.path, item.owner) for item in census.reportable) == (
        ("src/rust/ryu-js-ffi/src/lib.rs", "shared"),
    )
    assert "src/rust/ryu-js-ffi/Cargo.toml" in coverage_rust_roots.input_paths(tmp_path)
    assert coverage_rust_roots.shared_layout_engines(
        tmp_path / "spec/rust-package-layout.json"
    ) == ("rust_educational",)


def test_should_keep_designated_shared_support_in_denominator_when_rust_census_is_built(
    tmp_path: Path,
) -> None:
    # Given: moved native comparison support is test-only for imports, not a coverage exclusion.
    layout = _layout(("rust_burn", "rust_cubecl"))
    root = "src/rust/test_support"
    files = [f"{root}/canonical_comparison.rs", f"{root}/when_transport_tests.rs"]
    cast(list[str], layout["test_roots"]).append(root)
    layout["shared_test_support"] = [
        {
            "root": root,
            "owner": "shared",
            "consumers": ["rust_burn", "rust_cubecl", "rust_educational"],
            "files": files,
            "test_only": True,
            "coverage_classification": "instrumented_support",
        }
    ]
    (tmp_path / "spec").mkdir()
    (tmp_path / "spec/rust-package-layout.json").write_text(json.dumps(layout))
    members = sorted((*coverage_rust_roots.RUST_EDUCATIONAL_CRATES, "burn", "cubecl"))
    (tmp_path / "src/rust").mkdir(parents=True)
    (tmp_path / "src/rust/Cargo.toml").write_text("[workspace]\nmembers=" + json.dumps(members))
    for production in coverage_rust_roots.production_roots(tmp_path):
        (tmp_path / production).mkdir(parents=True, exist_ok=True)
    for relative in files:
        (tmp_path / relative).write_text("pub fn transport() {}\n")
    manifest = tmp_path / coverage_rust.RUST_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"files":[],"revision":1}\n')
    # When: the real census classifies the relocated executable helper and a standalone test.
    census = coverage_rust.build_rust_census(tmp_path, (SourceOwnershipEntry(root, "shared"),))
    # Then: executable support is reportable; only the existing standalone test regex excludes.
    assert [(row.path, row.owner) for row in census.reportable] == [(files[0], "shared")]
    assert [row.path for row in census.tests] == [files[1]]
    assert census.nonreportable == ()


@pytest.mark.parametrize(
    "field,replacement",
    [
        pytest.param("coverage_classification", "test_excluded", id="exclusion-refused"),
        pytest.param("test_only", False, id="production-use-refused"),
        pytest.param("consumers", ["rust_unregistered"], id="unregistered-engine-refused"),
        pytest.param("consumers", [], id="empty-consumer-roster-refused"),
        pytest.param("consumers", ["rust_burn", "rust_burn"], id="duplicate-consumer-refused"),
        pytest.param("consumers", ["rust_cubecl", "rust_burn"], id="unordered-consumers-refused"),
        pytest.param("files", ["src/rust/test_support/../engine.rs"], id="escape-refused"),
    ],
)
def test_should_refuse_shared_support_designation_when_classification_or_ownership_drifts(
    field: str,
    replacement: object,
) -> None:
    # Given: one field attempts to widen ownership or exclude executable support from coverage.
    layout = _layout(("rust_burn", "rust_cubecl"))
    cast(list[str], layout["test_roots"]).append("src/rust/test_support")
    row: dict[str, object] = {
        "root": "src/rust/test_support",
        "owner": "shared",
        "consumers": ["rust_burn", "rust_cubecl", "rust_educational"],
        "files": ["src/rust/test_support/canonical_comparison.rs"],
        "test_only": True,
        "coverage_classification": "instrumented_support",
    }
    row[field] = replacement
    layout["shared_test_support"] = [row]
    # When: the existing layout reader receives the changed designation.
    # Then: drift is refused before a census or architecture bypass.
    with pytest.raises(ValueError, match="Rust shared test support"):
        coverage_rust_roots.shared_test_support(layout)


@pytest.mark.parametrize(
    "consumer,educational_designated,extra",
    [
        pytest.param("rust_burn", False, False, id="burn-test-consumer"),
        pytest.param("rust_cubecl", False, False, id="cubecl-test-consumer"),
        pytest.param("rust_educational", False, False, id="undesignated-engine-not-admitted"),
        pytest.param("rust_educational", True, False, id="added-educational-test-consumer"),
        pytest.param("rust_unregistered", True, False, id="unregistered-engine-not-admitted"),
        pytest.param("rust_burn", True, True, id="unenumerated-source-refused"),
    ],
)
def test_should_bind_only_designated_consumers_when_architecture_unit_resolves_shared_support(
    tmp_path: Path,
    consumer: str,
    educational_designated: bool,
    extra: bool,
) -> None:
    # Given: the actual native-family layout unit and one enumerated shared transport file.
    root = _fixture(tmp_path, ("rust_burn", "rust_cubecl"))
    document = json.loads((root / "spec/rust-package-layout.json").read_bytes())
    relative = "src/rust/test_support/canonical_comparison.rs"
    path = root / relative
    path.parent.mkdir()
    path.write_text("pub fn transport() {}\n")
    document["test_roots"].append("src/rust/test_support")
    document["shared_test_support"] = [
        {
            "root": "src/rust/test_support",
            "owner": "shared",
            "consumers": ["rust_burn", "rust_cubecl"]
            + (["rust_educational"] if educational_designated else []),
            "files": [relative],
            "test_only": True,
            "coverage_classification": "instrumented_support",
        }
    ]
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    layout = LayoutInput(
        root,
        document,
        "spec/rust-package-layout.json",
        frozenset({"rust_educational", "rust_burn", "rust_cubecl"}),
        decision,
        load_dependency_matrix(decision),
    )
    if extra:
        (path.parent / "foreign.rs").write_text("pub fn foreign() {}\n")
    # When: the same designation reader used by real _crate_unit constructs its source whitelist.
    # Then: only named consumers receive exact files, and an added unenumerated file fires refusal.
    if extra:
        with pytest.raises(ArchitectureEdgeError, match="source census differs"):
            _shared_test_sources(layout, consumer)
    else:
        assert _shared_test_sources(layout, consumer) == (
            frozenset()
            if consumer == "rust_unregistered"
            or (consumer == "rust_educational" and not educational_designated)
            else frozenset({path.resolve()})
        )


def test_should_reject_rust_source_when_outside_declared_crate_roots(tmp_path: Path) -> None:
    # Given: an ordinary source plus a test-looking file under an undeclared crate
    for root in coverage_rust.RUST_PRODUCTION_ROOTS:
        (tmp_path / root).mkdir(parents=True)
    source = tmp_path / "src/rust/contracts/src/lib.rs"
    rogue = tmp_path / "src/rust/rogue/tests/forged.rs"
    for path in (source, rogue):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("pub fn value() {}\n")
    manifest = tmp_path / coverage_rust.RUST_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"files":[],"revision":1}\n')
    ownership = (SourceOwnershipEntry("src/rust/contracts/src", "shared"),)
    # When: the family census is built
    with pytest.raises(
        coverage_rust.RustMissingSourceReportError,
        match="COV001_RUST_MISSING_SOURCE_REPORT",
    ):
        # Then: a name such as tests/ cannot silently expand the denominator grammar
        coverage_rust.build_rust_census(tmp_path, ownership)


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("unknown-path", id="unknown-path"),
        pytest.param("boolean-revision", id="boolean-revision"),
        pytest.param("nonfinite-revision", id="nonfinite-revision"),
    ),
)
def test_should_reject_census_when_nonreportable_manifest_is_invalid(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: a copied path-only manifest with an unknown path or invalid revision
    manifest = tmp_path / "rust-nonreportable-files.json"
    content = (_REPOSITORY_ROOT / coverage_rust.RUST_NONREPORTABLE_PATH).read_text()
    if mutation == "unknown-path":
        source_path = cast(str, json.loads(content)["files"][0]["path"])
        content = content.replace(source_path, "src/rust/contracts/src/missing.rs", 1)
    elif mutation == "boolean-revision":
        content = content.replace('"revision":1', '"revision":true')
    else:
        content = content.replace('"revision":1', '"revision":1e999')
    manifest.write_text(content)
    engines = load_engine_ids(_REPOSITORY_ROOT / "spec/engines.json")
    ownership = load_source_ownership(_REPOSITORY_ROOT / "spec/source-ownership.json", engines)
    # When: the source-only module projection is authenticated
    with pytest.raises(
        coverage_rust.RustUnboundExclusionError,
        match="COV001_RUST_UNBOUND_EXCLUSION",
    ):
        # Then: invalid membership cannot narrow the compiler-mapped denominator
        coverage_rust.build_rust_census(_REPOSITORY_ROOT, ownership, manifest)


def test_should_resolve_current_source_when_only_path_membership_is_declared(
    tmp_path: Path,
) -> None:
    # Given: a current source object and a path-only classification with a short reason
    relative = "src/rust/contracts/src/lib.rs"
    actual = tmp_path / relative
    actual.parent.mkdir(parents=True)
    actual.write_text("pub use crate::current::*;\n")
    source = coverage_source.census_source_file(tmp_path, actual, (), owner="shared")
    manifest = tmp_path / "rust-nonreportable-files.json"
    manifest.write_text(
        json.dumps(
            {"files": [{"path": source.path, "reason": "facade"}], "revision": 1},
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    # When: the manifest resolves against current measured source contents
    rows = coverage_rust._load_nonreportable(manifest, {source.path: source})
    # Then: the runtime census object is preserved rather than an old content fingerprint
    assert rows == (source,)


def test_should_register_shared_component_minimum_when_rust_census_includes_auxiliary_crates() -> (
    None
):
    # Given: the complete live Rust reportable census and registered shared component minimums.
    census = _live_census()
    registry = json.loads((_REPOSITORY_ROOT / "spec/quality-gates.json").read_text())
    minimums = cast(dict[str, object], registry["shared_component_minimums"])
    expected_wasm_floor = 8400
    # When: every shared Rust reportable source resolves to its native coverage component.
    shared_components = {
        coverage_components.component_for_source(_REPOSITORY_ROOT, source.path, source.owner)
        for source in census.reportable
        if source.owner == "shared"
    }
    # Then: every shared Rust crate, including auxiliary kamerton-wasm, has a valid floor.
    assert "rust_shared:kamerton-wasm" in shared_components
    assert minimums["rust_shared:kamerton-wasm"] == expected_wasm_floor
    missing = sorted(shared_components - set(minimums))
    assert missing == []
    assert all(is_coverage_minimum(minimums[name]) for name in shared_components)
