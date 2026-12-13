"""Explicit preview metadata and diagnostic claim controls."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_object,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime.registry import _verify_registered_engine
from kamerton_benchmark.time_budget.measurement_selection import train_session_parameters
from kamerton_quality.architecture_edges.architecture_edges_fixtures import fixture_engine_row
from kamerton_quality.gate_registry import (
    COMPLEXITY_SEMANTICS,
    DUPLICATION_COMMAND,
    QualityComponent,
    RegistryError,
    SourceBudgets,
    load_engine_ids,
    load_quality_components,
    require_complete_component_census,
)


def test_should_import_the_harness_when_only_its_declared_runtime_package_is_available(
    tmp_path: Path,
) -> None:
    # Given: the installed declared dependencies and only this candidate's harness source root.
    root = Path(__file__).resolve().parents[4]
    environment = {**os.environ, "PYTHONPATH": (root / "tools/test-harness/src").as_posix()}
    command = (
        sys.executable,
        "-c",
        "import sys; import kamerton_benchmark.runtime.registry; "
        "assert not any(name.startswith('kamerton_quality') for name in sys.modules)",
    )
    # When: a separate bounded host interpreter imports the real registry outside the checkout.
    result = subprocess.run(
        command, cwd=tmp_path, env=environment, check=False, capture_output=True, timeout=10
    )
    # Then: the packaged neutral reader creates no undeclared quality-package runtime edge.
    assert result.returncode == 0, result.stderr.decode()


def test_should_resolve_docs_against_explicit_root_when_registry_location_is_alternate(
    tmp_path: Path,
) -> None:
    # Given: documentation under the repository and a rich registry outside its spec directory.
    root = tmp_path / "repository"
    root.mkdir()
    (root / "README.md").write_text("Explicit repository documentation")
    registry = tmp_path / "alternate.json"
    registry.write_text(
        json.dumps(
            {
                "engines": [
                    {
                        "engine_id": "dotnet_educational",
                        "status": "preview",
                        "documentation": dict.fromkeys(
                            [
                                "status",
                                "roadmap",
                                "limitations",
                                "build",
                                "reproduction",
                                "hardware",
                                "help",
                            ],
                            "README.md",
                        ),
                    }
                ]
            }
        )
    )
    # When: an alternate registry is loaded with the command's declared repository root.
    identifiers = load_engine_ids(registry, repository_root=root)
    # Then: refs resolve only within that root, not relative to an arbitrary registry parent.
    assert identifiers == ("dotnet_educational",)


@pytest.mark.parametrize(
    ("field", "value", "allowed"),
    [
        pytest.param("status", "preview", True, id="preview_keeps_quality_scope"),
        pytest.param("status", "accepted", True, id="explicit_accepted_metadata"),
        pytest.param("id_only", None, False, id="id_only_row_refused"),
        pytest.param("status", "failed", False, id="unknown_status"),
        pytest.param("status", None, False, id="missing_status"),
        pytest.param("documentation", None, False, id="missing_documentation"),
        pytest.param("documentation", "README.md", False, id="nonobject_documentation"),
        pytest.param("documentation.help", None, False, id="missing_help"),
        pytest.param("documentation.help", "", False, id="empty_help"),
        pytest.param("documentation.help", "README.md\0", False, id="nul_reference"),
        pytest.param("engine_id", "dotnet\0educational", False, id="nul_identifier"),
        pytest.param("documentation.help", "/etc/passwd", False, id="absolute_reference"),
        pytest.param("documentation.help", "../README.md", False, id="parent_escape"),
        pytest.param("documentation.help", "absent.md", False, id="missing_reference"),
        pytest.param("documentation.help", "escape.md", False, id="symlink_escape"),
        pytest.param("documentation.help", "inside-link.md", False, id="contained_symlink"),
        pytest.param("documentation.help", "directory", False, id="directory_not_document"),
        pytest.param("documentation.extra", "README.md", False, id="extra_documentation_key"),
        pytest.param("extra", "unreviewed", False, id="extra_row_field"),
    ],
)
def test_should_require_complete_metadata_when_explicit_engine_status_is_registered(
    tmp_path: Path, field: str, value: object, allowed: bool
) -> None:
    # Given: one explicit fake registry and contained documentation, with one adjacent mutation.
    root = tmp_path / "repository"
    (root / "spec").mkdir(parents=True)
    (root / "README.md").write_text("Status, limitations and reproduction fixture.\n")
    (root / "escape.md").symlink_to(tmp_path / "outside.md")
    (root / "inside-link.md").symlink_to(root / "README.md")
    (root / "directory").mkdir()
    documents: dict[str, object] = dict.fromkeys(
        ["status", "roadmap", "limitations", "build", "reproduction", "hardware", "help"],
        "README.md",
    )
    row: dict[str, object] = {
        "engine_id": "dotnet_educational",
        "status": "preview",
        "documentation": documents,
    }
    rows = [row]
    target, separator, child = field.partition(".")
    if field == "id_only":
        row = {"engine_id": "dotnet_educational"}
        rows = [row]
    elif value is None:
        (documents if separator else row).pop(child if separator else target)
    else:
        (documents if separator else row)[child if separator else target] = value
    registry = root / "spec/engines.json"
    registry.write_text(json.dumps({"engines": rows}))
    # When: the ordinary quality and real-family harness locator share the same strict row reader.
    if allowed:
        identifiers = load_engine_ids(registry)
        _verify_registered_engine(root, "dotnet_educational")
    else:
        with pytest.raises(RegistryError):
            load_engine_ids(registry)
        with pytest.raises(BenchmarkError) as caught:
            _verify_registered_engine(root, "dotnet_educational")
        identifiers = ()
    # Then: preview receives unchanged quality/coverage IDs; invalid metadata never admits a row.
    assert identifiers == (("dotnet_educational",) if allowed else ())
    if not allowed:
        assert caught.value.code == "BENCH_ENGINE_REGISTRY"


def _diagnostic_plan_document(root: Path, digests: JsonObject, publication: bool) -> JsonObject:
    meas_normative = require_object(
        load_json(root / "spec/decisions/MEAS-001.json", "MEAS-001")["normative_value"],
        "MEAS-001 normative_value",
    )
    parameters = train_session_parameters(meas_normative, train_cycle_length=1, change=None)
    parameters.pop("state_retention", None)
    require_object(parameters["fitness"], "fitness")["power_profile"] = "performance"
    parameters["lock_identity"] = str(root / "build/machine.lock")
    scenario_path = root / "benchmarks/profiles/fake-scenario.json"
    scenario_path.parent.mkdir(parents=True, exist_ok=True)
    scenario_path.write_bytes(b"{}")
    scen_sha = hashlib.sha256(b"{}").hexdigest()
    workload_bytes = canonical_json_bytes(
        {
            "scenario_manifest": {
                "path": "benchmarks/profiles/fake-scenario.json",
                "byte_count": 2,
                "sha256": scen_sha,
            }
        }
    )
    (root / "benchmarks/profiles/fake.json").write_bytes(workload_bytes)
    ref: JsonObject = {
        "path": "benchmarks/profiles/fake.json",
        "byte_count": len(workload_bytes),
        "sha256": hashlib.sha256(workload_bytes).hexdigest(),
    }
    return {
        "schema": "kamerton.benchmark-plan/v1",
        "plan_id": "dotnet-educational-diagnostic",
        "run_mode": "development",
        "report_kind": "correctness",
        "publication_eligible": publication,
        "decision_digests": digests,
        "measurement_parameters": parameters,
        "cells": [
            {
                "cell_id": "dotnet-educational-diagnostic",
                "engine_id": "dotnet_educational",
                "backend_id": "cpu_scalar",
                "profile_id": "tiny_education",
                "operation": "train",
                "phase_id": "ordinary_train_session_completed_work_v1",
                "requested_execution": {
                    "engine_id": "dotnet_educational",
                    "backend_id": "cpu_scalar",
                    "provider_id": "project_owned_scalar",
                    "configuration_id": "dotnet_educational_cpu_scalar_bf16",
                    "target_id": "cpu",
                    "device_id": "host_cpu",
                    "master_dtype": "bf16",
                    "compute_dtype": "bf16",
                    "accumulation_dtype": "fp32",
                    "storage_dtype": "bf16",
                    "materialization_permission": "forbid",
                },
                "route_binding": {
                    "argv": ["/bin/true"],
                    "environment": {},
                    "runtime_inputs": [],
                    "build_outputs": [ref],
                    "producer_identity_sha256": "0" * 64,
                    "qualification": None,
                    "gpu_device_path": None,
                },
                "training_profile": ref,
                "estimated_memory_bytes": 67108864,
                "iteration_batch_size": 1,
                "timeout_seconds": 10,
            }
        ],
    }


@pytest.mark.parametrize(
    "publication",
    [pytest.param(False, id="diagnostic_allowed"), pytest.param(True, id="claim_refused")],
)
def test_should_refuse_release_claim_when_diagnostic_plan_requests_publication(
    tmp_path: Path, publication: bool
) -> None:
    # Given: a current development diagnostic plan with only its publication field changed.
    source_root = Path(__file__).resolve().parents[4]
    root = tmp_path / "repository"
    (root / "spec/decisions").mkdir(parents=True)
    digests: JsonObject = {}
    scen_rel = Path("spec/decisions/SCEN-001.json")
    scen_bytes = (source_root / scen_rel).read_bytes()
    (root / scen_rel).write_bytes(scen_bytes)
    digests["SCEN-001"] = hashlib.sha256(scen_bytes).hexdigest()
    meas_doc = load_json(source_root / "spec/decisions/MEAS-001.json", "MEAS-001")
    norm = require_object(meas_doc["normative_value"], "normative")
    proc = require_object(norm["ordinary_train_session_completed_work"], "train procedure")
    proc["selected_sampling"] = {
        **require_object(proc["selected_sampling"], "sampling"),
        "interval_count": 9,
        "starts_per_point": 3,
        "interval_schedule": [3, 3, 3],
    }
    sel_budget = require_object(proc["selected_time_budget"], "budget")
    for removed in ("session_seconds", "wall_time_seconds", "slow_point_wall_time_seconds"):
        sel_budget.pop(removed, None)
    sel_budget.update(
        min_warm_rounds=6,
        warm_time_cap_seconds=600,
        scored_run_budget_seconds=900,
        load_compile_budget_seconds=600,
    )
    meas_bytes = canonical_json_bytes(meas_doc)
    (root / "spec/decisions/MEAS-001.json").write_bytes(meas_bytes)
    digests["MEAS-001"] = hashlib.sha256(meas_bytes).hexdigest()
    path = root / "plan.json"
    path.write_bytes(canonical_json_bytes(_diagnostic_plan_document(root, digests, publication)))
    # When: the existing admission path parses the proposed plan, without engine execution.
    if publication:
        with pytest.raises(BenchmarkError, match="nonpublishable") as caught:
            load_plan(root, path)
        plan = None
    else:
        plan = load_plan(root, path)
    # Then: no merely registered/preview engine can acquire a release claim from a development plan.
    assert (plan is None) == publication
    if publication:
        assert caught.value.code == "BENCH_PLAN_PUBLICATION"


def _write_json(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def _quality_document() -> dict[str, object]:
    return {
        "complexity_semantics": dict(COMPLEXITY_SEMANTICS),
        "components": [
            {
                "component_id": "quality_tools",
                "gates": {
                    gate: [list(DUPLICATION_COMMAND)]
                    if gate == "duplication"
                    else [["python", "-V"]]
                    for gate in ("duplication", "format", "lint", "test", "typecheck")
                },
                "kind": "interpreted",
                "path": ".",
                "source_budgets": {
                    "class_lines": 300,
                    "function_lines": 80,
                    "mccabe": 10,
                    "source_lines": 450,
                },
            }
        ],
        "required_compiled_gates": ["build", "duplication", "format", "lint", "test", "typecheck"],
        "required_interpreted_gates": ["duplication", "format", "lint", "test", "typecheck"],
    }


def _compiled_quality_document() -> dict[str, object]:
    document = _quality_document()
    components = document["components"]
    assert isinstance(components, list)
    component = components[0]
    assert isinstance(component, dict)
    component["kind"] = "compiled"
    gates = component["gates"]
    assert isinstance(gates, dict)
    gates["build"] = [["dotnet", "build"]]
    return document


@pytest.mark.parametrize(
    "native_cut",
    (
        pytest.param((), id="cpp"),
        pytest.param(("rust_cubecl",), id="cubecl"),
        pytest.param(("rust_burn", "rust_cubecl"), id="burn-cubecl"),
    ),
)
@pytest.mark.parametrize(
    "include_mojo", (pytest.param(False, id="pre-mojo"), pytest.param(True, id="mojo"))
)
@pytest.mark.parametrize("include_julia", (False, True), ids=("pre-julia", "julia"))
def test_should_accept_serial_stage_when_component_ids_equal_engine_ids(
    native_cut: tuple[str, ...],
    include_mojo: bool,
    include_julia: bool,
) -> None:
    # Given: the exact C++/native predecessor and its single Mojo successor.
    engines = tuple(
        sorted(
            (
                "cpp_hip",
                "cpp_kokkos",
                "dotnet_educational",
                "dotnet_optimized",
                "python_triton",
                "rust_educational",
                *native_cut,
                *(("mojo",) if include_mojo else ()),
                *(("julia",) if include_julia else ()),
            )
        )
    )
    identifiers = {
        "benchmark_tui",
        "canonical_reference",
        "docs_site",
        "hardware_limits_native",
        "quality_tools",
        "smoke_harness",
        *engines,
    }
    components = tuple(
        QualityComponent(
            identifier,
            "compiled",
            Path(),
            {},
            SourceBudgets(450, 80, 300, 10),
        )
        for identifier in sorted(identifiers)
    )
    # When: the CLI's existing complete-census binding is evaluated without gate execution.
    require_complete_component_census(components, engines)
    # Then: every engine and non-engine control has its exact component identity.
    assert {component.component_id for component in components} == identifiers


def test_should_refuse_engine_alias_when_mojo_component_id_differs() -> None:
    # Given: the selected serial successor but an incorrectly aliased Mojo component.
    engines = (
        "cpp_hip",
        "cpp_kokkos",
        "dotnet_educational",
        "dotnet_optimized",
        "mojo",
        "python_triton",
        "rust_educational",
    )
    identifiers = {
        "benchmark_tui",
        "canonical_reference",
        "docs_site",
        "hardware_limits_native",
        "quality_tools",
        "smoke_harness",
        *engines,
    }
    identifiers.remove("mojo")
    identifiers.add("mojo_gpu_max")
    components = tuple(
        QualityComponent(
            identifier,
            "compiled",
            Path(),
            {},
            SourceBudgets(450, 80, 300, 10),
        )
        for identifier in sorted(identifiers)
    )
    # When: the CLI's complete-census binding is evaluated.
    with pytest.raises(RegistryError, match="census differs"):
        # Then: a route label cannot substitute for the engine's component ID.
        require_complete_component_census(components, engines)


def test_should_accept_literal_commands_when_registry_is_complete(tmp_path: Path) -> None:
    # Given: A complete interpreted-component registry with literal gate commands.
    registry_path = tmp_path / "quality.json"
    _write_json(registry_path, _quality_document())
    # When: The quality components are loaded from the registry.
    components = load_quality_components(registry_path, tmp_path)
    # Then: The literal test command is preserved exactly.
    assert components[0].gates["test"] == (("python", "-V"),)


def test_should_fail_when_required_gate_is_missing(tmp_path: Path) -> None:
    # Given: An interpreted component whose required test gate is absent.
    document = _quality_document()
    components = document["components"]
    assert isinstance(components, list)
    component = components[0]
    assert isinstance(component, dict)
    gates = component["gates"]
    assert isinstance(gates, dict)
    del gates["test"]
    registry_path = tmp_path / "quality.json"
    _write_json(registry_path, document)
    # When: The incomplete quality registry is loaded.
    with pytest.raises(RegistryError, match="gate set is incomplete"):
        # Then: Registry validation rejects the incomplete gate set.
        load_quality_components(registry_path, tmp_path)


def test_should_require_build_gate_when_component_is_compiled(tmp_path: Path) -> None:
    # Given: A compiled component whose required build gate is absent.
    document = _compiled_quality_document()
    components = document["components"]
    assert isinstance(components, list)
    component = components[0]
    assert isinstance(component, dict)
    gates = component["gates"]
    assert isinstance(gates, dict)
    del gates["build"]
    registry_path = tmp_path / "quality.json"
    _write_json(registry_path, document)
    # When: The compiled quality registry is loaded.
    with pytest.raises(RegistryError, match="gate set is incomplete"):
        # Then: Registry validation rejects the missing build gate.
        load_quality_components(registry_path, tmp_path)


def test_should_accept_five_literal_gates_when_component_is_compiled(tmp_path: Path) -> None:
    # Given: A compiled component declaring all five literal gates.
    document = _compiled_quality_document()
    registry_path = tmp_path / "quality.json"
    _write_json(registry_path, document)
    # When: The complete compiled registry is loaded.
    loaded = load_quality_components(registry_path, tmp_path)
    # Then: The literal build command is admitted unchanged.
    assert loaded[0].gates["build"] == (("dotnet", "build"),)


def test_should_require_compiled_declaration_when_compiled_component_exists(tmp_path: Path) -> None:
    # Given: A compiled component without the top-level compiled-gate declaration.
    document = _compiled_quality_document()
    del document["required_compiled_gates"]
    registry_path = tmp_path / "quality.json"
    _write_json(registry_path, document)
    # When: The registry loader validates the compiled component contract.
    with pytest.raises(RegistryError, match="required compiled gates are incomplete"):
        # Then: Validation rejects the missing compiled-gate declaration.
        load_quality_components(registry_path, tmp_path)


def test_should_accept_empty_array_when_engine_registry_is_empty(tmp_path: Path) -> None:
    # Given: An engine registry containing the canonical empty engine array.
    registry_path = tmp_path / "engines.json"
    _write_json(registry_path, {"engines": []})
    # When: Engine identifiers are loaded from the registry.
    engines = load_engine_ids(registry_path)
    # Then: The loader returns the exact empty engine tuple.
    assert engines == ()


def test_should_fail_when_registry_invents_version_field(tmp_path: Path) -> None:
    # Given: An engine registry with an unauthorized schema-version field.
    registry_path = tmp_path / "engines.json"
    _write_json(registry_path, {"engines": [], "schema_version": "1"})
    # When: The engine registry is validated.
    with pytest.raises(RegistryError, match="fields differ"):
        # Then: Validation rejects the invented field set.
        load_engine_ids(registry_path)


def test_should_reject_duplicate_key_when_registry_json_is_ambiguous(tmp_path: Path) -> None:
    # Given: An engine registry containing duplicate JSON keys.
    registry_path = tmp_path / "engines.json"
    registry_path.write_text('{"engines":[],"engines":[]}', encoding="utf-8")
    # When: The ambiguous registry document is loaded.
    with pytest.raises(RegistryError, match="duplicate JSON key"):
        # Then: Duplicate-key validation rejects the document.
        load_engine_ids(registry_path)


@pytest.mark.parametrize(
    ("document", "message"),
    (
        pytest.param({"engines": "none"}, "engines must be an array", id="non-array"),
        pytest.param({"engines": ["engine"]}, "must be an object", id="non-object"),
        pytest.param({"engines": [{"wrong": "id"}]}, "fields differ", id="wrong-fields"),
        pytest.param(
            {"engines": [{"engine_id": "only_id"}]}, "fields differ or status must be", id="id-only"
        ),
        pytest.param({"engines": [fixture_engine_row("")]}, "nonempty NUL-free", id="empty-id"),
        pytest.param(
            {"engines": [fixture_engine_row("same"), fixture_engine_row("same")]},
            "engine registry identifiers must be unique and sorted",
            id="duplicate",
        ),
        pytest.param(
            {"engines": [fixture_engine_row("zeta"), fixture_engine_row("alpha")]},
            "engine registry identifiers must be unique and sorted",
            id="unsorted",
        ),
    ),
)
def test_should_reject_registry_when_engine_rows_are_ambiguous(
    tmp_path: Path, document: object, message: str
) -> None:
    # Given: An engine registry with the selected ambiguous row defect.
    (tmp_path / "README.md").write_text("Fixture engine documentation.\n", encoding="utf-8")
    path = tmp_path / "spec/engines.json"
    _write_json(path, document)
    # When: Engine identifiers are loaded from the defective registry.
    with pytest.raises(RegistryError, match=message):
        # Then: Validation rejects the ambiguous engine rows.
        load_engine_ids(path)
