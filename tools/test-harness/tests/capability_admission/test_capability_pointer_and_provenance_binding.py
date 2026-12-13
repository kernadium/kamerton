"""Pointer-shape, provenance-class, strict-predicate and strict-type capability controls."""

from __future__ import annotations

import copy

import pytest
from benchmark_capability_answer_support import synthetic_capability_reference
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_admission import verify_route_capability_answers

from capability_admission.capability_evidence_fixture_support import (
    CPP_HIP,
    JAX,
    JULIA_HOST,
    MOJO_GPU,
    REACTANT,
    REACTANT_CPU,
    RUST_EDU,
    RouteSpec,
    rebind_evidence,
    route_fixture,
)


def _device_row(report: JsonObject) -> JsonObject:
    return require_object(
        require_array(require_object(report["capabilities"], "caps")["device_rows"], "devices")[0],
        "device",
    )


def _predicate_row(report: JsonObject, suffix: str) -> JsonObject:
    predicates = require_array(
        require_object(report["capabilities"], "caps")["predicate_rows"], "predicates"
    )
    return next(
        require_object(row, "row")
        for row in predicates
        if str(require_object(row, "row")["predicate_id"]).endswith(suffix)
    )


@pytest.mark.parametrize(
    "attack",
    [
        pytest.param("witness-pointer-forges-matrix-core", id="witness-pointer-matrix-core"),
        pytest.param("unrelated-top-level-boolean", id="unrelated-top-level-boolean"),
        pytest.param("dtype-predicates-contradiction", id="dtype-predicates-contradiction"),
    ],
)
def test_should_reject_unrecognized_or_contradicted_predicate_pointer_when_evidence_is_verified(
    attack: str,
) -> None:
    # Given: unmodified or cross-checked capability evidence with a forged predicate pointer.
    if attack == "witness-pointer-forges-matrix-core":
        report, evidence, output, execution = route_fixture(RUST_EDU)
        device = _device_row(report)
        bf16 = require_object(require_array(device["dtype_capabilities"], "dtypes")[0], "bf16")
        bf16["native_matrix_core_on_this_device"] = True
        device["instruction_routes"] = [
            {"dtype": "bf16", "mechanism_kind": "matrix", "claimed": True}
        ]
        row = _predicate_row(report, ".bf16.native_matrix_core_on_this_device")
        row["predicate_value"] = True
        row.pop("missing_proof")
        row["evidence_reference"] = synthetic_capability_reference(
            require_object(evidence["device_key"], "dk"),
            evidence,
            output,
            "/witness_results/0/passed",
            str(row["predicate_id"]),
        )
    elif attack == "unrelated-top-level-boolean":
        report, evidence, _output, execution = route_fixture(JAX)
        evidence["unrelated_boolean"] = True
        output = rebind_evidence(report, evidence, assessment_mode="self_hash")
        row = _predicate_row(report, ".bf16.type_present")
        require_object(row["evidence_reference"], "ref")["evidence_json_pointer"] = (
            "/unrelated_boolean"
        )
    else:
        report, evidence, _output, execution = route_fixture(REACTANT)
        evidence["matmul_probes"] = [
            {"dtype": "bf16", "library_accelerated": "not_claimed"},
            {"dtype": "fp32", "library_accelerated": True},
        ]
        output = rebind_evidence(report, evidence, assessment_mode="self_hash")
        device = _device_row(report)
        fp32 = require_object(require_array(device["dtype_capabilities"], "dtypes")[1], "fp32")
        fp32["library_accelerated"] = True
        row = _predicate_row(report, ".fp32.library_accelerated")
        row["predicate_value"] = True
        require_object(row["evidence_reference"], "ref")["evidence_json_pointer"] = (
            "/matmul_probes/1/library_accelerated"
        )
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: unrecognized pointer shapes and contradicted dtype_predicates fail closed.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    "attack",
    [
        pytest.param("fixture-byte-count-forges-cu", id="fixture-byte-count-forges-cu"),
        pytest.param("unrelated-not-exposed-string", id="unrelated-not-exposed-string"),
        pytest.param("reported-points-to-query-result", id="reported-points-to-query-result"),
        pytest.param("portable-lanes-on-wrong-fact", id="portable-lanes-on-wrong-fact"),
    ],
)
def test_should_reject_unrecognized_topology_pointer_when_slot_borrows_unrelated_field(
    attack: str,
) -> None:
    # Given: a valid route fixture whose topology slot borrows a non-topology pointer shape.
    if attack == "fixture-byte-count-forges-cu":
        report, evidence, output, execution = route_fixture(RUST_EDU)
        topology = require_object(_device_row(report)["topology"], "topology")
        topology["compute_unit_count"] = {
            "slot_state": "reported",
            "value": "1",
            "provenance": synthetic_capability_reference(
                require_object(evidence["device_key"], "dk"),
                evidence,
                output,
                "/fixture_identity/byte_count",
                "compute_unit_count",
            ),
        }
    elif attack == "unrelated-not-exposed-string":
        report, evidence, _output, execution = route_fixture(CPP_HIP)
        evidence["unrelated_state"] = "not_exposed"
        output = rebind_evidence(report, evidence, assessment_mode="self_hash")
        topology = require_object(_device_row(report)["topology"], "topology")
        l1_cap = require_object(
            require_object(require_object(topology["cache_hierarchy"], "ch")["l1"], "l1")[
                "capacity"
            ],
            "cap",
        )
        require_object(l1_cap["non_exposure_evidence"], "ref")["evidence_json_pointer"] = (
            "/unrelated_state"
        )
    elif attack == "reported-points-to-query-result":
        report, evidence, output, execution = route_fixture(CPP_HIP)
        topology = require_object(_device_row(report)["topology"], "topology")
        cu = require_object(topology["compute_unit_count"], "cu")
        cu["value"] = "reported"
        require_object(cu["provenance"], "prov")["evidence_json_pointer"] = (
            "/topology_queries/0/query_result"
        )
    else:
        report, evidence, _output, execution = route_fixture(RUST_EDU)
        evidence["portable_runtime_query"] = {"selected_f32_lanes": "16"}
        output = rebind_evidence(report, evidence, assessment_mode="self_hash")
        topology = require_object(_device_row(report)["topology"], "topology")
        topology["compute_unit_count"] = {
            "slot_state": "reported",
            "value": "16",
            "provenance": synthetic_capability_reference(
                require_object(evidence["device_key"], "dk"),
                evidence,
                output,
                "/portable_runtime_query/selected_f32_lanes",
                "compute_unit_count",
            ),
        }
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: borrowed non-topology or wrong-slot pointers fail closed.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    "attack",
    [
        pytest.param("measured-named-target-predicate", id="measured-named-target-predicate"),
        pytest.param("unknown-provenance-predicate", id="unknown-provenance-predicate"),
        pytest.param("measured-named-target-topology", id="measured-named-target-topology"),
    ],
)
def test_should_reject_unhandled_provenance_class_when_evidence_reference_is_verified(
    attack: str,
) -> None:
    # Given: a valid cpp_hip fixture with a measured_for_named_target or unknown provenance class.
    report, evidence, output, execution = route_fixture(CPP_HIP)
    if attack == "measured-named-target-topology":
        topology = require_object(_device_row(report)["topology"], "topology")
        ref = require_object(
            require_object(topology["compute_unit_count"], "cu")["provenance"], "prov"
        )
        ref.pop("executed_device_identity")
        ref.pop("query_id")
        ref["provenance_class"] = "measured_for_named_target"
        ref["named_target_id"] = "foreign_named_gpu"
    else:
        row = _predicate_row(report, ".bf16.type_present")
        ref = require_object(row["evidence_reference"], "ref")
        ref.pop("executed_device_identity")
        ref.pop("query_id")
        if attack == "measured-named-target-predicate":
            ref["provenance_class"] = "measured_for_named_target"
            ref["named_target_id"] = "foreign_named_gpu"
        else:
            ref["provenance_class"] = "unrecognized_provenance"
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: unwhitelisted provenance classes are refused.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(RUST_EDU, id="rust-educational"),
        pytest.param(JULIA_HOST, id="julia-openblas"),
        pytest.param(REACTANT, id="julia-reactant-rocm"),
        pytest.param(REACTANT_CPU, id="julia-reactant-cpu"),
    ],
)
def test_should_reject_off_prefix_strict_scalar_predicate_id_when_battery_fails(
    spec: RouteSpec,
) -> None:
    # Given: strict-scalar evidence with a failing witness and an off-prefix predicate_id omitted
    # from the report.
    report, evidence, _output, execution = route_fixture(spec)
    first = require_object(require_array(evidence["witness_results"], "witnesses")[0], "witness")
    first["observed_bits"] = "0000000000000002"
    first["passed"] = False
    evidence["predicate_value"] = False
    evidence["predicate_id"] = "unrelated_foreign_strict_scalar"
    predicates = require_array(
        require_object(report["capabilities"], "caps")["predicate_rows"], "predicates"
    )
    report["capabilities"] = require_object(report["capabilities"], "caps") | {
        "predicate_rows": [
            row
            for row in predicates
            if not str(require_object(row, "row")["predicate_id"]).endswith(
                ".execution_environment_strict_scalar_semantics"
            )
        ]
    }
    output = rebind_evidence(report, evidence, assessment_mode=spec.mode)
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: off-prefix strict-scalar predicate_id cannot hide a failing strict-scalar verdict.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    "attack",
    [
        pytest.param("topology-slots-slot-state-bypass", id="topology-slots-slot-state-bypass"),
        pytest.param("topology-slots-bare-string", id="topology-slots-bare-string"),
        pytest.param("bool-int-reported-topology", id="bool-int-reported-topology"),
        pytest.param("bool-int-compile-predicate", id="bool-int-compile-predicate"),
        pytest.param("bool-false-producer-exit-code", id="bool-false-producer-exit-code"),
    ],
)
def test_should_reject_reason_bypass_and_bool_int_confusion_when_evidence_is_verified(
    attack: str,
) -> None:
    # Given: a valid cpp_hip fixture perturbed with a slot reason bypass or bool/int substitution.
    report, evidence, _output, execution = route_fixture(CPP_HIP)
    topology = require_object(_device_row(report)["topology"], "topology")
    l1_cap = require_object(
        require_object(require_object(topology["cache_hierarchy"], "ch")["l1"], "l1")["capacity"],
        "cap",
    )
    if attack == "topology-slots-slot-state-bypass":
        evidence["topology_slots"] = {
            "cache_hierarchy.l1.capacity": {
                "slot_state": "not_exposed",
                "reason_code": "actual_reason",
            }
        }
        output = rebind_evidence(report, evidence, assessment_mode="self_hash")
        l1_cap["reason_code"] = "forged_different_reason"
        require_object(l1_cap["non_exposure_evidence"], "ref")["evidence_json_pointer"] = (
            "/topology_slots/cache_hierarchy.l1.capacity/slot_state"
        )
    elif attack == "topology-slots-bare-string":
        evidence["topology_slots"] = {"cache_hierarchy.l1.capacity": "not_exposed"}
        output = rebind_evidence(report, evidence, assessment_mode="self_hash")
        require_object(l1_cap["non_exposure_evidence"], "ref")["evidence_json_pointer"] = (
            "/topology_slots/cache_hierarchy.l1.capacity"
        )
    elif attack == "bool-int-reported-topology":
        require_object(require_array(evidence["topology_queries"], "queries")[0], "query")[
            "value"
        ] = True
        output = rebind_evidence(report, evidence, assessment_mode="self_hash")
        require_object(topology["compute_unit_count"], "cu")["value"] = 1
    elif attack == "bool-int-compile-predicate":
        output = rebind_evidence(report, evidence, assessment_mode="self_hash")
        row = _predicate_row(report, ".bf16.type_present")
        ref = require_object(row["evidence_reference"], "ref")
        ref.pop("executed_device_identity")
        ref.pop("query_id")
        ref["provenance_class"] = "compile_target"
        ref["target_identity"] = copy.deepcopy(_device_row(report)["target_identity"])
        ref["capability_predicate"] = {
            "predicate_id": row["predicate_id"],
            "predicate_value": 1,
        }
    else:
        output = rebind_evidence(report, evidence, assessment_mode="self_hash")
        row = _predicate_row(report, ".bf16.type_present")
        require_object(row["evidence_reference"], "ref")["producer_exit_code"] = False
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: reason bypasses and bool/int type confusion fail closed.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


def test_should_accept_genuine_producer_pointer_shapes_when_all_fields_join() -> None:
    # Given: fixtures exercising matmul_probes, portable_runtime_query, topology_slots and
    # mojo slot_state topology queries.
    reactant_report, reactant_ev, _out, reactant_ex = route_fixture(REACTANT)
    require_object(require_array(reactant_ev["dtype_predicates"], "dtypes")[1], "fp32")[
        "library_accelerated"
    ] = True
    reactant_ev["matmul_probes"] = [
        {"dtype": "bf16", "library_accelerated": False},
        {"dtype": "fp32", "library_accelerated": True},
    ]
    reactant_out = rebind_evidence(reactant_report, reactant_ev, assessment_mode="self_hash")
    require_object(
        require_array(_device_row(reactant_report)["dtype_capabilities"], "dtypes")[1], "fp32"
    )["library_accelerated"] = True
    reactant_row = _predicate_row(reactant_report, ".fp32.library_accelerated")
    reactant_row["predicate_value"] = True
    require_object(reactant_row["evidence_reference"], "ref")["evidence_json_pointer"] = (
        "/matmul_probes/1/library_accelerated"
    )
    jax_report, jax_ev, _out, jax_ex = route_fixture(JAX)
    jax_ev["topology_slots"] = {
        "compute_unit_count": {"slot_state": "reported", "value": "40"},
        "cache_hierarchy.l1.capacity": {
            "slot_state": "not_exposed",
            "reason_code": "runtime_query_not_exposed",
        },
    }
    jax_out = rebind_evidence(jax_report, jax_ev, assessment_mode="self_hash")
    jax_topo = require_object(_device_row(jax_report)["topology"], "topology")
    require_object(require_object(jax_topo["compute_unit_count"], "cu")["provenance"], "prov")[
        "evidence_json_pointer"
    ] = "/topology_slots/compute_unit_count/value"
    require_object(
        require_object(
            require_object(require_object(jax_topo["cache_hierarchy"], "ch")["l1"], "l1")[
                "capacity"
            ],
            "cap",
        )["non_exposure_evidence"],
        "ref",
    )["evidence_json_pointer"] = "/topology_slots/cache_hierarchy.l1.capacity"
    rust_report, rust_ev, _out, rust_ex = route_fixture(RUST_EDU)
    rust_ev["portable_runtime_query"] = {"selected_f32_lanes": "16"}
    rust_out = rebind_evidence(rust_report, rust_ev)
    rust_wave = require_object(
        require_object(_device_row(rust_report)["topology"], "topology")["wave_width"], "wave"
    )
    rust_wave["value"] = "16"
    require_object(rust_wave["provenance"], "prov")["evidence_json_pointer"] = (
        "/portable_runtime_query/selected_f32_lanes"
    )
    mojo_report, mojo_ev, _out, mojo_ex = route_fixture(MOJO_GPU)
    for row in require_array(mojo_ev["topology_queries"], "queries"):
        item = require_object(row, "row")
        item["slot_identifier"] = item.pop("fact_id")
        item["slot_state"] = item.pop("query_result")
    mojo_out = rebind_evidence(mojo_report, mojo_ev)
    mojo_topo = require_object(_device_row(mojo_report)["topology"], "topology")
    for level in ("l1", "l2", "llc"):
        for field in ("capacity", "line_size"):
            ref = require_object(
                require_object(
                    require_object(
                        require_object(mojo_topo["cache_hierarchy"], "ch")[level], level
                    )[field],
                    "slot",
                )["non_exposure_evidence"],
                "ref",
            )
            ref["evidence_json_pointer"] = str(ref["evidence_json_pointer"]).replace(
                "/query_result", "/slot_state"
            )
    # When: each genuine producer shape is verified.
    verify_route_capability_answers(reactant_report, reactant_ev, reactant_out, reactant_ex)
    verify_route_capability_answers(jax_report, jax_ev, jax_out, jax_ex)
    verify_route_capability_answers(rust_report, rust_ev, rust_out, rust_ex)
    verify_route_capability_answers(mojo_report, mojo_ev, mojo_out, mojo_ex)
    # Then: all four producer pointer shapes authenticate without error.
    assert reactant_row["predicate_value"] is True
