"""Mechanical current-gate and explicit prospective-layout ownership controls, not admission."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from kamerton_quality import cli
from kamerton_quality.architecture_edges import architecture_edges_fixtures as fixtures
from kamerton_quality.architecture_edges.architecture_edges import check_architecture_edges
from kamerton_quality.architecture_edges.architecture_edges_model import ArchitectureEdgeError
from kamerton_quality.architecture_edges.architecture_edges_ratchet import baseline_document
from kamerton_quality.architecture_edges.architecture_edges_rust_units import (
    RUST_ENGINE_MODULE_ROLES,
)
from kamerton_quality.manual_core import manual_core

from tools.quality.tests.source_organization.source_budget_test_support import git_comparison_base

_REPOSITORY = Path(__file__).resolve().parents[4]
_ROLE_IDS = (*RUST_ENGINE_MODULE_ROLES.values(),)


def _fixture(tmp_path: Path) -> Path:
    return fixtures.write_known_good_fixture(_REPOSITORY, tmp_path / "fixture")


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("conditional", [False, True], ids=["ordinary", "target_conditional"])
@pytest.mark.parametrize("selected", [False, True], ids=["installed_owner", "prospective_owner"])
def test_should_reject_a_nonowner_codec_when_only_its_manifest_declares_it(
    tmp_path: Path,
    conditional: bool,
    selected: bool,
) -> None:
    # Given: a known-good tree whose non-owner shared TensorPack crate declares the codec only.
    root = _fixture(tmp_path)
    if selected:
        _contracts_writer(root)
        _select_contracts_codec(root)
    manifest = root / "src/rust/tensorpack/Cargo.toml"
    declaration = "ryu-js.workspace = true\n"
    if conditional:
        declaration = "\n[target.'cfg(target_arch = \"wasm32\")'.dependencies]\n" + declaration
    manifest.write_text(manifest.read_text() + declaration, encoding="utf-8")
    # When: the real existing architecture audit scans the manifest, not a Buffer source probe.
    findings = check_architecture_edges(root).findings
    # Then: direct ordinary and conditional declarations fail at their non-owner manifest.
    assert [(row.rule_id, row.path) for row in findings] == [
        ("ARCH_EDGE_EXCEPTION_SCOPE", "src/rust/tensorpack/Cargo.toml")
    ]


@pytest.mark.parametrize("illegal", [False, True], ids=["real_clean_control", "real_illegal_edge"])
@pytest.mark.parametrize("manual_passed", [False, True], ids=["manual_failure", "manual_success"])
def test_should_enforce_architecture_ratchet_when_registered_acceptance_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    illegal: bool,
    manual_passed: bool,
) -> None:
    # Given: a reviewed clean allowance and independently active manual-core guards.
    root = _fixture(tmp_path)
    _json(
        root / "spec/architecture-baseline.json",
        baseline_document(
            check_architecture_edges(root).identities,
            "b" * 40,
        ),
    )
    path = root / "src/rust/educational/src/random_number_generation.rs"
    comparison = git_comparison_base(root)
    if illegal:
        path.write_text("use ryu_js::Buffer;\n" + path.read_text(), encoding="utf-8")
    monkeypatch.setattr(cli, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path: ())
    monkeypatch.setattr(cli, "run_registered_gates", lambda *_args, **_kwargs: True)
    calls: list[Path] = []

    def manual_check(repository_root: Path) -> SimpleNamespace:
        calls.append(repository_root)
        return SimpleNamespace(status="passed" if manual_passed else "failed", findings=())

    monkeypatch.setattr(manual_core, "check_manual_core", manual_check)
    monkeypatch.setattr(
        "kamerton_benchmark.forward_session.reference.committed_answers."
        "audit_committed_reference_answers",
        lambda _root: (),
    )
    monkeypatch.setattr(cli, "verify_dependency_inventory", lambda _root: None)
    monkeypatch.setattr(cli, "check_dependency_document", lambda _root: None)
    # When: both registered acceptance routes and the explicit report command run.
    arguments = argparse.Namespace(
        repository_root=root, require_complete=False, comparison_ref=comparison
    )
    statuses = (cli._run_check(arguments), cli._run_ci_check(arguments))
    report_arguments = cli.build_parser().parse_args(
        ["architecture-edges", "--repository-root", str(root)]
    )
    report_status = report_arguments.handler(report_arguments)
    report = _read(root / "build/quality/architecture-edges.json")
    # Then: both guards gate both routes; the standalone report still exposes raw findings.
    assert calls == [root.resolve(), root.resolve()]
    assert statuses == ((0, 0) if manual_passed and not illegal else (1, 1))
    assert report_status == (1 if illegal else 0)
    assert report["status"] == ("failed" if illegal else "passed")
    assert [row["rule_id"] for row in report["findings"]] == (
        ["ARCH_EDGE_EXCEPTION_SCOPE"] if illegal else []
    )


def _contracts_writer(root: Path) -> None:
    configuration = root / "src/rust/educational/src/configuration.rs"
    configuration.write_text("pub struct Model;\n", encoding="utf-8")
    engine_manifest = root / "src/rust/educational/Cargo.toml"
    engine_manifest.write_text(
        engine_manifest.read_text().replace("ryu-js.workspace = true\n", ""),
        encoding="utf-8",
    )
    manifest = root / "src/rust/contracts/Cargo.toml"
    manifest.write_text(
        manifest.read_text() + "\n[dependencies]\nryu-js.workspace = true\n",
        encoding="utf-8",
    )
    source = root / "src/rust/contracts/src/lib.rs"
    source.write_text("use ryu_js::Buffer;\n" + source.read_text(), encoding="utf-8")


def _select_contracts_codec(root: Path) -> None:
    path = root / "spec/decisions/ARCH-001.json"
    decision = _read(path)
    codec = decision["normative_value"]["allowed_external_codecs"][0]
    codec["permitted_owners"] = ["configuration", "shared:kamerton-contracts"]
    codec["dependency_edge"]["from_owner"] = "shared:kamerton-contracts"
    _json(path, decision)


@pytest.mark.parametrize("selected", [False, True], ids=["current_owner", "prospective_owner"])
def test_should_require_explicit_ownership_when_a_candidate_contracts_writer_is_audited(
    tmp_path: Path,
    selected: bool,
) -> None:
    # Given: a toy contracts writer; only the synthetic prospective ARCH owner is varied.
    root = _fixture(tmp_path)
    _contracts_writer(root)
    if selected:
        _select_contracts_codec(root)
    # When: the same checker derives ownership from the supplied fixture decision.
    result = check_architecture_edges(root)
    # Then: ordinary source preparation alone cannot authorize the unstamped new owner.
    assert result.status == ("passed" if selected else "failed")
    assert {row.rule_id for row in result.findings} == (
        set() if selected else {"ARCH_EDGE_EXCEPTION_SCOPE"}
    )


def _multi_rust(root: Path, register: bool) -> None:
    path = root / "spec/rust-package-layout.json"
    layout = _read(path)
    layout.pop("engine_id")
    layout["schema"] = "kamerton.rust-package-layout/v1"
    layout["engines"] = [
        {"engine_id": name, "module_roles": dict(RUST_ENGINE_MODULE_ROLES)}
        for name in ("rust_educational", "rust_cubecl")
    ]
    shutil.copytree(root / "src/rust/educational", root / "src/rust/cubecl")
    manifest = root / "src/rust/cubecl/Cargo.toml"
    manifest.write_text(
        manifest.read_text().replace("kamerton-educational", "kamerton-cubecl"),
        encoding="utf-8",
    )
    application = root / "src/rust/cubecl/src/main.rs"
    application.write_text(
        application.read_text().replace("kamerton_educational", "kamerton_cubecl"),
        encoding="utf-8",
    )
    layout["crates"].append(
        {
            "crate_name": "kamerton-cubecl",
            "owner": "engine:rust_cubecl",
            "production_root": "src/rust/cubecl/src",
            "manifest_path": "src/rust/cubecl/Cargo.toml",
        }
    )
    _json(path, layout)
    if register:
        registry = root / "spec/engines.json"
        document = _read(registry)
        document["engines"].append(fixtures.fixture_engine_row("rust_cubecl"))
        document["engines"].sort(key=lambda row: row["engine_id"])
        _json(registry, document)


@pytest.mark.parametrize(
    "register", [False, True], ids=["prospective_only", "synthetic_registered"]
)
def test_should_bind_each_recorded_engine_only_when_the_synthetic_registry_selects_it(
    tmp_path: Path,
    register: bool,
) -> None:
    # Given: an explicitly prospective v2 record in a toy fixture, never the protected real layout.
    root = _fixture(tmp_path)
    _multi_rust(root, register)
    # When: both current v2 readers derive the declared census and the owning source units.
    result = check_architecture_edges(root)
    engines = {row.engine_id for row in result.units if row.projection_id == "rust"}
    # Then: declaration alone does not activate a prospective engine or reuse another's source.
    assert result.status == "passed"
    assert engines == (
        {None, "rust_educational", "rust_cubecl"} if register else {None, "rust_educational"}
    )
    assert all(
        row.map_source.startswith("record") for row in result.units if row.projection_id == "rust"
    )


def test_should_refuse_when_a_v2_engine_has_no_owning_crate(tmp_path: Path) -> None:
    # Given: a synthetic registered v2 engine whose sole owner binding is removed.
    root = _fixture(tmp_path)
    _multi_rust(root, True)
    path = root / "spec/rust-package-layout.json"
    document = _read(path)
    document["crates"] = [row for row in document["crates"] if row["owner"] != "engine:rust_cubecl"]
    _json(path, document)
    # When: the source-owning v2 reader runs.
    # Then: an empty engine is a failed record, not an omitted successful audit.
    with pytest.raises(ArchitectureEdgeError, match="exactly one"):
        check_architecture_edges(root)


def _cpp(root: Path) -> None:
    decision_path = root / "spec/decisions/ARCH-001.json"
    decision = _read(decision_path)
    decision["normative_value"]["architecture_conformance_artifacts"].append(
        {"projection_id": "cpp", "path": "spec/cpp-package-layout.json"}
    )
    _json(decision_path, decision)
    registry_path = root / "spec/engines.json"
    registry = _read(registry_path)
    registry["engines"].append(fixtures.fixture_engine_row("cpp_hip"))
    registry["engines"].sort(key=lambda row: row["engine_id"])
    _json(registry_path, registry)
    base = "src/cpp/hip/include"
    for role in _ROLE_IDS:
        path = root / base / role / "facade.hpp"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#include <vector>\n", encoding="utf-8")
    _json(
        root / "spec/cpp-package-layout.json",
        {
            "schema": "kamerton.cpp-package-layout/v1",
            "shared_packages": [],
            "engines": [
                {
                    "engine_id": "cpp_hip",
                    "package": {"production_roots": [base]},
                    "facade_paths": [
                        {"facade_id": role, "paths": [f"{base}/{role}"]} for role in _ROLE_IDS
                    ],
                }
            ],
        },
    )


@pytest.mark.parametrize("illegal", [False, True], ids=["lawful", "engine_optimizer_sibling"])
def test_should_audit_recorded_cpp_edges_when_the_projection_is_designated(
    tmp_path: Path,
    illegal: bool,
) -> None:
    # Given: the installed C++ schema shape with every recorded facade in a synthetic fixture.
    root = _fixture(tmp_path)
    _cpp(root)
    if illegal:
        path = root / "src/cpp/hip/include/engine/facade.hpp"
        path.write_text('#include "optimizer/facade.hpp"\n' + path.read_text(), encoding="utf-8")
    # When: the same registry-derived architecture audit reaches the C++ projection.
    result = check_architecture_edges(root)
    # Then: a complete lawful unit is audited, and its adjacent sibling edge is rejected.
    assert "cpp_hip" in {row.unit_id for row in result.units}
    assert result.status == ("failed" if illegal else "passed")
    assert [row.rule_id for row in result.findings] == (
        ["ARCH_EDGE_ENGINE_OPTIM"] if illegal else []
    )


_COMPONENTS = tuple(
    component
    for component in fixtures.SYNTHETIC_BASE_COMPONENT_IDS
    if component != "rust_educational"
)
_COMPONENTS_WITH_DOTNET = (*_COMPONENTS[:1], "dotnet_educational", *_COMPONENTS[1:])
_COMPONENTS_WITH_OPTIMIZED_DOTNET = (
    *_COMPONENTS[:1],
    "dotnet_educational",
    "dotnet_optimized",
    *_COMPONENTS[1:],
)


@pytest.mark.parametrize(
    ("engine_ids", "component_ids"),
    (
        ((), _COMPONENTS),
        (("dotnet_educational",), _COMPONENTS_WITH_DOTNET),
        (
            ("dotnet_educational", "rust_educational"),
            (*_COMPONENTS_WITH_DOTNET, "rust_educational"),
        ),
        (
            ("dotnet_educational", "dotnet_optimized", "rust_educational"),
            (*_COMPONENTS_WITH_OPTIMIZED_DOTNET, "rust_educational"),
        ),
    ),
    ids=(
        "pre-engine",
        "dotnet-active",
        "dotnet-and-rust-active",
        "optimized-dotnet-and-rust-active",
    ),
)
def test_should_execute_aggregate_when_every_registered_gate_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine_ids: tuple[str, ...],
    component_ids: tuple[str, ...],
) -> None:
    # Given: an aggregate run in which every registered gate passes
    fixtures.write_known_good_gate_fixture(_REPOSITORY, tmp_path)
    components = tuple(SimpleNamespace(component_id=value, gates={}) for value in component_ids)
    calls: list[str] = []
    reuse_requests: list[bool] = []

    def gates(*_args: object, reuse: bool = False, recording: object = None) -> bool:
        assert recording is not None  # every check run keeps per-command logs
        reuse_requests.append(reuse)
        return True

    monkeypatch.setattr(cli, "validate_quality_registry", lambda *_args: components)
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path: engine_ids)
    monkeypatch.setattr(cli, "run_registered_gates", gates)
    monkeypatch.setattr(cli, "run_source_tree_checks", lambda *_args: True)
    monkeypatch.setattr(cli, "verify_dependency_inventory", lambda _root: calls.append("inventory"))
    monkeypatch.setattr(cli, "check_dependency_document", lambda _root: calls.append("document"))
    arguments = argparse.Namespace(
        repository_root=tmp_path,
        require_complete=True,
        comparison_ref=git_comparison_base(tmp_path),
    )
    # When: the aggregate command executes
    exit_code = cli._run_check(arguments)
    # Then: the aggregate succeeds
    assert exit_code == 0
    assert reuse_requests == [False]
    assert calls == ["inventory", "document"]


@pytest.mark.parametrize("recorded", (False, True), ids=("missing-owner", "recorded-kernel-owner"))
def test_should_classify_path_mounted_kernel_only_when_source_layout_records_its_owner(
    tmp_path: Path, recorded: bool
) -> None:
    # Given: the current explicit role-reader convention and one path-mounted CubeCL kernel.
    root = _fixture(tmp_path)
    _multi_rust(root, True)
    source = root / "src/rust/cubecl/src"
    library = source / "kernels/library_matmul.rs"
    library.parent.mkdir(exist_ok=True)
    library.write_text("pub fn multiply() {}\n", encoding="utf-8")
    declaration = '#[path = "kernels/library_matmul.rs"]\nmod library_matmul;\n'
    (source / "lib.rs").write_text((source / "lib.rs").read_text() + declaration, encoding="utf-8")
    for name in ("engine.rs", "runner.rs"):
        path = source / name
        path.write_text(
            "use crate::library_matmul::multiply;\n" + path.read_text(), encoding="utf-8"
        )
    if recorded:
        path = root / "spec/rust-package-layout.json"
        layout = _read(path)
        owner = next(row for row in layout["engines"] if row["engine_id"] == "rust_cubecl")
        owner["module_roles"]["library_matmul"] = "kernels"
        _json(path, layout)
    # When: actual source edges and module ownership pass through the existing reader/matrix.
    result = check_architecture_edges(root)
    findings = [row for row in result.findings if "library_matmul" in row.path + row.message]
    # Then: truthful registration classifies both imports; an absent owner still fails closed.
    if recorded:
        assert result.status == "passed" and not findings
    else:
        assert {row.path for row in findings} == {
            "src/rust/cubecl/src/engine.rs",
            "src/rust/cubecl/src/runner.rs",
            "src/rust/cubecl/src/kernels/library_matmul.rs",
        }
        assert all(row.rule_id == "ARCH_EDGE_UNCLASSIFIED" for row in findings)
