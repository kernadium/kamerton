"""Device-free controls for the prospective serial Rust shared-owner/layout/COV joins."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.architecture_edges.architecture_edges_model import (
    ArchitectureEdgeError,
    evaluate_edge,
)
from kamerton_quality.coverage_rust import coverage_rust, coverage_rust_input, coverage_rust_roots
from kamerton_quality.source_ownership.source_ownership import (
    SourceOwnershipError,
    load_source_ownership,
    owner_for_path,
)

from tools.quality.tests.rust_inputs.rust_shared_layout_fixture import (
    _census,
    _fixture,
    _layout,
    _units,
    _write,
)

_REPOSITORY = Path(__file__).resolve().parents[4]
_RUST_EDUCATIONAL_ROOT_COUNT = 10
_NATIVE_BUILD_HOST_COUNT = 2
_NATIVE_VENDOR_FILE_COUNT = 26


@pytest.mark.parametrize(
    "engines", [("rust_cubecl",), ("rust_cubecl", "rust_burn")], ids=["rust_cubecl", "rust_burn"]
)
def test_should_count_both_consumed_hosts_once_when_native_source_is_selected(
    tmp_path: Path, engines: tuple[str, ...]
) -> None:
    # Given: the registered serial native fixture actually imports the exact shared LLVM verifier.
    root = _fixture(tmp_path, engines)
    # When: the same ownership/module walker audits every Cargo-consumed host source.
    _matrix, units = _units(root, frozenset(("rust_educational", *engines)))
    hosts = tuple(unit for unit in units if unit.context.unit_id.startswith("rust_build_host:"))
    # Then: both files have independent shared units, not consumer-engine aliases.
    assert len(hosts) == _NATIVE_BUILD_HOST_COUNT
    assert {host.anchor for host in hosts} == {
        coverage_rust_roots.BUILD_HOST_PATH,
        coverage_rust_roots.NATIVE_LLVM_BUILD_HOST_PATH,
    }
    assert all(host.file_count == 1 and not host.findings for host in hosts)
    assert all(not unit.findings for unit in units)


def test_should_bind_consumed_shared_build_source_when_rust_educational_v2_is_selected(
    tmp_path: Path,
) -> None:
    # Given: the selected nine-crate workspace, ten roots and one consumed shared build source.
    root = _fixture(tmp_path)
    # When: the existing census, ownership and edge readers use that exact record.
    census = _census(root)
    fields = coverage_rust_input.input_fields(root, census)
    matrix, units = _units(root)
    host = next(unit for unit in units if unit.context.unit_id.startswith("rust_build_host:"))
    source = next(
        item for item in census.production if item.path == coverage_rust_roots.BUILD_HOST_PATH
    )
    # Then: build-host source is counted once as shared, audited outside module trees and bound.
    assert source.owner == "shared"
    assert len([item for item in census.production if item.path == source.path]) == 1
    assert host.file_count == 1 and host.edges and not host.findings
    assert all(evaluate_edge(matrix, host.context, edge) is None for edge in host.edges)
    assert (
        tuple(
            row["path"]
            for row in cast(Sequence[Mapping[str, object]], fields["rust_coverage_input_files"])
        )
        == coverage_rust_roots.RUST_EDUCATIONAL_INPUT_PATHS
    )
    assert len(coverage_rust_roots.production_roots(root)) == _RUST_EDUCATIONAL_ROOT_COUNT


@pytest.mark.parametrize("source_present", [False, True], ids=["empty-crate", "extra-source"])
def test_should_reject_extra_workspace_crates_when_rust_educational_selectors_are_bounded(
    tmp_path: Path,
    source_present: bool,
) -> None:
    # Given: an extra workspace member that the nine explicit Cargo selectors would not compile.
    root = _fixture(tmp_path)
    members = [*coverage_rust_roots.RUST_EDUCATIONAL_CRATES, "rogue"]
    _write(root, "src/rust/Cargo.toml", "[workspace]\nmembers=" + json.dumps(members))
    _write(root, "src/rust/rogue/Cargo.toml", '[package]\nname="rogue"\n')
    if source_present:
        _write(root, "src/rust/rogue/src/lib.rs", "pub struct Rogue;\n")
    # When: the same production census seam is requested.
    with pytest.raises(
        coverage_rust.RustMissingSourceReportError, match="workspace members differ"
    ):
        # Then: even an empty extra crate fails, not only one with reportable source.
        _census(root)


def test_should_reject_undeclared_source_when_workspace_members_still_match(tmp_path: Path) -> None:
    # Given: workspace members match but an undeclared crate contains a test-looking Rust file.
    root = _fixture(tmp_path)
    _write(root, "src/rust/rogue/tests/hidden.rs", "pub struct Hidden;\n")
    # When: the complete family source walk runs.
    with pytest.raises(coverage_rust.RustMissingSourceReportError, match="outside declared crates"):
        # Then: selectors and standalone-test names cannot hide extra source.
        _census(root)


@pytest.mark.parametrize(
    "kind", ["manifest", "layout", "build-host"], ids=["manifest", "layout", "build-host"]
)
def test_should_change_bound_identity_when_an_rust_educational_input_changes(
    tmp_path: Path, kind: str
) -> None:
    # Given: bound current nine-crate input metadata.
    root = _fixture(tmp_path)
    before = coverage_rust_input.input_fields(root, _census(root))
    relative = {
        "manifest": "src/rust/diagnostics/Cargo.toml",
        "layout": "spec/rust-package-layout.json",
        "build-host": coverage_rust_roots.BUILD_HOST_PATH,
    }[kind]
    path = root / relative
    path.write_text(path.read_text() + "\n")
    # When: the ordinary identity projection is recomputed.
    after = coverage_rust_input.input_fields(root, _census(root))
    # Then: no new shared manifest, layout or build entry escapes post-bind authentication.
    assert before != after


@pytest.mark.parametrize(
    "mutation",
    ["missing", "symlink", "elsewhere", "codec-nonowner"],
    ids=["missing", "symlink", "elsewhere", "codec-nonowner"],
)
def test_should_refuse_unowned_build_source_when_the_manifest_is_audited(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: the ordinary build entry has one source/designation/owner violation.
    root = _fixture(tmp_path)
    source = root / coverage_rust_roots.BUILD_HOST_PATH
    if mutation == "missing":
        source.unlink()
    elif mutation == "symlink":
        source.unlink()
        source.symlink_to(root / "src/rust/contracts/src/lib.rs")
    elif mutation == "elsewhere":
        manifest = root / "src/rust/educational/Cargo.toml"
        manifest.write_text(
            manifest.read_text().replace("build_support/rustc_identity.rs", "other.rs")
        )
    else:
        source.write_text("use ryu_js::Buffer;\n")
        manifest = root / "src/rust/educational/Cargo.toml"
        manifest.write_text(manifest.read_text() + '\n[build-dependencies]\nryu-js="1.0.3"\n')
    # When: the same owner audits the mutated build source and its Cargo consumer.
    # Then: exact designation failures and a direct non-owner codec import remain distinct.
    if mutation != "codec-nonowner":
        with pytest.raises(ArchitectureEdgeError, match="shared designation"):
            _units(root)
    else:
        matrix, units = _units(root)
        host = next(unit for unit in units if unit.context.unit_id.startswith("rust_build_host:"))
        assert len(host.edges) == 1
        finding = evaluate_edge(matrix, host.context, host.edges[0])
        assert finding is not None
        assert finding.rule_id == "ARCH_EDGE_EXCEPTION_SCOPE"


def test_should_refuse_consumed_shared_source_when_its_native_owner_is_missing(
    tmp_path: Path,
) -> None:
    # Given: an actual native shared source with its current owner declaration missing.
    root = _fixture(tmp_path)
    path = root / "spec/source-ownership.json"
    document = json.loads(path.read_bytes())
    document["entries"] = [
        row for row in document["entries"] if row["path"] != "src/rust/configuration/src"
    ]
    path.write_text(json.dumps(document))
    # When: the real parser and resolver check this consumed native source.
    with pytest.raises(SourceOwnershipError, match="OWN105"):
        # Then: an unowned source cannot disappear behind removed stage bookkeeping.
        owner_for_path(
            "src/rust/configuration/src/lib.rs", load_source_ownership(path, ("rust_educational",))
        )


def test_should_reject_unconsumed_build_host_source_when_declared_roots_are_audited(
    tmp_path: Path,
) -> None:
    # Given: a shipped build-host file with no Cargo consumer under the tenth census root.
    root = _fixture(tmp_path)
    _write(root, "src/rust/runner_support/build_support/hidden_tests.rs", "use std::env;\n")
    # When: the edge audit reconciles that complete directory with its declaration.
    with pytest.raises(ArchitectureEdgeError, match="unconsumed source"):
        # Then: even a test-looking file cannot sit outside both source graphs.
        _units(root)


@pytest.mark.parametrize(
    "mutation",
    ["match", "missing", "extra", "order", "duplicate", "type", "absent", "single_crate"],
    ids=["match", "missing", "extra", "order", "duplicate", "type", "absent", "single_crate"],
)
def test_should_bind_collected_roots_to_cov_when_the_authenticated_decision_changes(
    tmp_path: Path, mutation: str
) -> None:
    # Given: actual selected nine-crate source and the authenticated COV root declaration.
    root = _fixture(tmp_path)
    roots = list(coverage_rust_roots.RUST_EDUCATIONAL_PRODUCTION_ROOTS)
    if mutation == "missing":
        roots.remove("src/rust/runner_support/build_support")
    elif mutation == "extra":
        roots.append("src/rust/foreign/src")
    elif mutation == "order":
        roots.reverse()
    elif mutation == "duplicate":
        roots.append(roots[0])
    elif mutation == "single_crate":
        roots = list(coverage_rust.RUST_PRODUCTION_ROOTS)
    decision: dict[str, object] = {
        "denominator": {"rust": {"production_roots": None if mutation == "type" else roots}}
    }
    if mutation == "absent":
        decision = {}
    # When: the same collector seam receives the decision loaded by the ordinary coverage gate.
    # Then: matching roots count the build host once; every exact root mismatch refuses.
    if mutation == "match":
        census = _census(root, decision)
        assert (
            sum(item.path == coverage_rust_roots.BUILD_HOST_PATH for item in census.production) == 1
        )
    else:
        with pytest.raises(
            coverage_rust.RustMissingSourceReportError,
            match="Rust COV production roots differ from the selected layout census",
        ):
            _census(root, decision)


@pytest.mark.parametrize(
    ("engines", "crate_count", "root_count", "input_count"),
    [(("rust_cubecl",), 10, 11, 18), (("rust_cubecl", "rust_burn"), 11, 12, 19)],
    ids=["rust_cubecl", "rust_burn"],
)
def test_should_bind_owned_engine_artifacts_when_each_serial_registration_is_selected(
    tmp_path: Path, engines: tuple[str, ...], crate_count: int, root_count: int, input_count: int
) -> None:
    # Given: each actual serial layout, its exact workspace and independently owned engine roots.
    root = _fixture(tmp_path, engines)
    roots = coverage_rust_roots.production_roots(root)
    decision: dict[str, object] = {"denominator": {"rust": {"production_roots": list(roots)}}}
    # When: the ordinary ownership/census/input path consumes the registered cut and COV.
    census = _census(root, decision)
    files = cast(
        Sequence[Mapping[str, object]],
        coverage_rust_input.input_fields(root, census)["rust_coverage_input_files"],
    )
    # Then: no engine becomes shared, no new artifact escapes binding and build-host counts once.
    assert len(coverage_rust_roots.crate_names(root)) == crate_count
    assert len(roots) == root_count and len(files) == input_count
    assert "src/rust/cubecl/LLVM-BUNDLE.md" in {row["path"] for row in files}
    assert sum(item.path == coverage_rust_roots.BUILD_HOST_PATH for item in census.production) == 1
    for engine in engines:
        prefix = f"src/rust/{coverage_rust_roots.RUST_ENGINE_CRATES[engine]}/src/"
        owned = [item for item in census.production if item.path.startswith(prefix)]
        assert owned and all(item.owner == f"engine:{engine}" for item in owned)


@pytest.mark.parametrize(
    "mutation",
    ["early-Burn", "extra-registration", "shared-engine", "workspace", "COV"],
    ids=["early-Burn", "extra-registration", "shared-engine", "workspace", "COV"],
)
def test_should_refuse_crossed_registration_artifacts_when_a_new_engine_is_collected(
    tmp_path: Path, mutation: str
) -> None:
    # Given: one independently malformed source/registration join at the rust_cubecl cut.
    root = _fixture(tmp_path, ("rust_cubecl",))
    ownership_path = root / "spec/source-ownership.json"
    registered: tuple[str, ...] = ("rust_cubecl", "rust_educational")
    if mutation == "early-Burn":
        _write(root, "spec/rust-package-layout.json", json.dumps(_layout(("rust_burn",))))
        expected = "OWN104.*Rust coverage layout is not a serial engine census"
    elif mutation == "extra-registration":
        registered = ("rust_burn", *registered)
        expected = r"OWN104.*engine source root has no .*rs files: src/rust/burn/src"
    elif mutation == "shared-engine":
        document = json.loads(ownership_path.read_text())
        next(row for row in document["entries"] if row["path"] == "src/rust/cubecl/src")[
            "owner"
        ] = "shared"
        ownership_path.write_text(json.dumps(document))
        expected = "OWN104.*engine source owner differs:.*src/rust/cubecl/src"
    else:
        decision: dict[str, object] = {
            "denominator": {
                "rust": {"production_roots": list(coverage_rust_roots.production_roots(root))}
            }
        }
        if mutation == "workspace":
            manifest = root / "src/rust/Cargo.toml"
            manifest.write_text(manifest.read_text().replace('"cubecl"', '"burn", "cubecl"'))
            expected = "Rust workspace members differ from the selected serial crate census"
        else:
            decision = {
                "denominator": {
                    "rust": {
                        "production_roots": list(
                            coverage_rust_roots.RUST_EDUCATIONAL_PRODUCTION_ROOTS
                        )
                    }
                }
            }
            expected = "Rust COV production roots differ from the selected layout census"
    # When: the existing collector or source owner authenticates the corresponding crossed join.
    # Then: the exact expected mismatch fails, never an unrelated generic refusal.
    if mutation in {"workspace", "COV"}:
        with pytest.raises(coverage_rust.RustMissingSourceReportError, match=expected):
            _census(root, decision)
    else:
        with pytest.raises(SourceOwnershipError, match=expected):
            load_source_ownership(ownership_path, registered)
