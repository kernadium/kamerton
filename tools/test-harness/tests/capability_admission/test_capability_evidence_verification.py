"""Cross-family capability evidence verification controls across all non-.NET routes."""

from __future__ import annotations

import copy

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_array, require_object
from kamerton_benchmark.measurement.measurement_admission import verify_route_capability_answers

from capability_admission.capability_evidence_fixture_support import (
    CPP_HIP,
    CPP_KOKKOS,
    IREE,
    JAX,
    JULIA_HOST,
    MOJO_GPU,
    REACTANT,
    REACTANT_CPU,
    RUST_CUBECL,
    RUST_EDU,
    TRITON,
    RouteSpec,
    rebind_evidence,
    route_fixture,
)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        pytest.param("missing", "BENCH_SCHEMA_TYPE", id="missing-device-key"),
        pytest.param("foreign-device", "BENCH_ROUTE_CAPABILITY", id="foreign-device-id"),
        pytest.param("foreign-target", "BENCH_ROUTE_CAPABILITY", id="foreign-target-identity"),
        pytest.param("non-object", "BENCH_SCHEMA_TYPE", id="non-object-device-key"),
    ],
)
def test_should_reject_missing_or_foreign_evidence_device_key_when_route_answers_are_verified(
    fault: str, code: str
) -> None:
    # Given: a valid cpp_hip capability fixture whose evidence device_key is removed or altered.
    report, evidence, _output, execution = route_fixture(CPP_HIP)
    if fault == "missing":
        evidence.pop("device_key")
    elif fault == "foreign-device":
        require_object(evidence["device_key"], "dk")["device_id"] = "hip_gpu_other"
    elif fault == "foreign-target":
        require_object(require_object(evidence["device_key"], "dk")["target_identity"], "ti")[
            "value"
        ] = "hip_gpu_other"
    else:
        evidence["device_key"] = "not-an-object"
    output = rebind_evidence(report, evidence, assessment_mode="self_hash")
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: verification refuses the unjoined evidence device_key.
    assert failure.value.code == code


@pytest.mark.parametrize(
    ("spec", "bad_schema"),
    [
        pytest.param(CPP_HIP, None, id="cpp-hip-missing-schema"),
        pytest.param(CPP_HIP, "kamerton.wrong/v1", id="cpp-hip-wrong-schema"),
        pytest.param(RUST_EDU, "kamerton.wrong/v1", id="rust-edu-wrong-schema"),
        pytest.param(JULIA_HOST, "kamerton.wrong/v1", id="julia-cpu-wrong-schema"),
        pytest.param(TRITON, "kamerton.wrong/v1", id="triton-wrong-schema"),
        pytest.param(MOJO_GPU, "kamerton.wrong/v1", id="mojo-gpu-wrong-schema"),
        pytest.param(JAX, "kamerton.unexpected/v1", id="jax-unexpected-schema"),
    ],
)
def test_should_reject_missing_or_wrong_evidence_schema_when_route_evidence_is_verified(
    spec: RouteSpec, bad_schema: str | None
) -> None:
    # Given: route capability evidence with a missing, wrong, or unexpected schema field.
    mutated = RouteSpec(
        spec.engine_id,
        spec.backend_id,
        spec.provider_id,
        spec.device_id,
        bad_schema,
        spec.mode,
        spec.battery_revision,
    )
    report, evidence, output, execution = route_fixture(mutated)
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: verification rejects the schema mismatch.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    ("spec", "fault", "resident"),
    [
        pytest.param(CPP_HIP, "missing", False, id="cpp-hip-missing-id"),
        pytest.param(CPP_HIP, "forged", False, id="cpp-hip-forged-id"),
        pytest.param(JAX, "missing", False, id="jax-missing-id"),
        pytest.param(JAX, "forged", False, id="jax-forged-id"),
        pytest.param(TRITON, "forged", False, id="triton-forged-id"),
        pytest.param(IREE, "forged", False, id="iree-forged-id"),
        pytest.param(REACTANT_CPU, "forged", False, id="reactant-cpu-forged-id"),
        pytest.param(REACTANT, "forged", False, id="reactant-rocm-forged-id"),
        pytest.param(JULIA_HOST, "forged", False, id="julia-host-forged-id"),
        pytest.param(JULIA_HOST, "forged", True, id="julia-host-resident-forged-id"),
        pytest.param(RUST_EDU, "non-sha256", False, id="rust-non-sha256-id"),
    ],
)
def test_should_reject_missing_or_forged_assessment_identity_when_route_binds_evidence_hash(
    spec: RouteSpec, fault: str, resident: bool
) -> None:
    # Given: route capability evidence with a missing, forged, or malformed assessment_identity.
    report, evidence, _output, execution = route_fixture(spec, with_resident_forward=resident)
    if fault == "missing":
        evidence.pop("assessment_identity")
    elif fault == "forged":
        evidence["assessment_identity"] = "f" * 64
    else:
        evidence["assessment_identity"] = "not-a-digest"
    output = rebind_evidence(report, evidence)
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: forged or absent assessment_identity is refused.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


def _sync_strict_report_predicate(report: JsonObject, evidence: JsonObject) -> None:
    predicates = require_array(
        require_object(report["capabilities"], "caps")["predicate_rows"], "predicates"
    )
    for row in predicates:
        item = require_object(row, "row")
        if item["predicate_id"] == evidence["predicate_id"]:
            item["predicate_value"] = evidence["predicate_value"]
            require_object(item["evidence_reference"], "ref")["query_id"] = evidence[
                "assessment_identity"
            ]


def _mutate_strict_witnesses(evidence: JsonObject, spec: RouteSpec, fault: str) -> None:
    witnesses = require_array(evidence["witness_results"], "witnesses")
    if fault == "empty":
        witnesses.clear()
    elif fault == "partial":
        witnesses.pop()
    elif fault == "duplicate-same-length":
        witnesses[-1] = copy.deepcopy(witnesses[0])
    elif fault == "duplicate-extra":
        witnesses.append(copy.deepcopy(witnesses[0]))
    elif fault == "unknown-replaced":
        require_object(witnesses[-1], "witness")["witness_id"] = "unknown_witness_id"
    elif fault == "unknown-extra":
        witnesses.append(
            {
                "witness_id": "unknown_witness_id",
                "expected_bits": "0000000000000001",
                "observed_bits": "0000000000000001",
                "passed": True,
            }
        )
    elif fault == "wrong-revision":
        evidence["battery_revision"] = (
            "julia-strict-scalar-v1"
            if spec.battery_revision == "strict_scalar_semantics_battery_v1"
            else "strict_scalar_semantics_battery_v1"
        )
    elif fault == "observed-bits-mismatch":
        require_object(witnesses[0], "witness")["observed_bits"] = "0000000000000002"
    elif fault == "false-summary-matching-bits":
        require_object(witnesses[0], "witness")["passed"] = False
        evidence["predicate_value"] = False
    else:
        require_object(witnesses[0], "witness")["passed"] = False


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(RUST_EDU, id="rust-educational-25"),
        pytest.param(JULIA_HOST, id="julia-openblas-47"),
        pytest.param(REACTANT, id="julia-reactant-rocm-47"),
        pytest.param(REACTANT_CPU, id="julia-reactant-cpu-47"),
    ],
)
@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("empty", id="empty-roster"),
        pytest.param("partial", id="partial-roster"),
        pytest.param("duplicate-same-length", id="duplicate-replacing-entry"),
        pytest.param("duplicate-extra", id="duplicate-extra-entry"),
        pytest.param("unknown-replaced", id="unknown-replacing-entry"),
        pytest.param("unknown-extra", id="unknown-extra-entry"),
        pytest.param("wrong-revision", id="wrong-battery-revision"),
        pytest.param("observed-bits-mismatch", id="observed-bits-mismatch"),
        pytest.param("false-summary-matching-bits", id="false-summary-matching-bits"),
        pytest.param("verdict-contradiction", id="verdict-contradiction"),
    ],
)
def test_should_reject_incomplete_or_foreign_strict_witness_roster_when_route_claims_strict_scalar(
    spec: RouteSpec, fault: str
) -> None:
    # Given: strict-scalar route evidence whose witness roster, bits, or revision is corrupted.
    report, evidence, _output, execution = route_fixture(spec)
    _mutate_strict_witnesses(evidence, spec, fault)
    output = rebind_evidence(report, evidence, assessment_mode=spec.mode)
    _sync_strict_report_predicate(report, evidence)
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: inconsistent witness rosters, bit words, or verdicts fail closed.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(RUST_EDU, id="rust-educational-25"),
        pytest.param(JULIA_HOST, id="julia-openblas-47"),
        pytest.param(REACTANT, id="julia-reactant-rocm-47"),
        pytest.param(REACTANT_CPU, id="julia-reactant-cpu-47"),
    ],
)
def test_should_accept_consistent_false_strict_verdict_when_observed_bits_differ(
    spec: RouteSpec,
) -> None:
    # Given: strict-scalar evidence where one witness honestly fails with differing observed bits.
    report, evidence, _output, execution = route_fixture(spec)
    first = require_object(require_array(evidence["witness_results"], "witnesses")[0], "witness")
    first["observed_bits"] = "0000000000000002"
    first["passed"] = False
    evidence["predicate_value"] = False
    output = rebind_evidence(report, evidence, assessment_mode=spec.mode)
    _sync_strict_report_predicate(report, evidence)
    # When: route capability answers verify the complete roster and recomputed witness verdicts.
    verify_route_capability_answers(report, evidence, output, execution)
    # Then: the honest negative strict-scalar verdict is preserved and accepted.
    assert evidence["predicate_value"] is False


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("value-mismatch", id="provider-value-mismatch"),
        pytest.param("pointer-borrow", id="provider-pointer-borrow"),
        pytest.param("tampered-digest", id="provider-tampered-digest"),
        pytest.param("foreign-device", id="provider-foreign-device"),
        pytest.param("duplicate-id", id="duplicate-provider-id"),
        pytest.param("omitted-from-report", id="provider-omitted-from-report"),
        pytest.param("unclaimed-provider", id="provider-unclaimed"),
    ],
)
def test_should_reject_unjoined_provider_predicate_when_route_evidence_differs(fault: str) -> None:
    # Given: a valid python_triton fixture with one corrupted or omitted provider predicate.
    report, evidence, output, execution = route_fixture(TRITON)
    predicates = require_array(
        require_object(report["capabilities"], "caps")["predicate_rows"], "predicates"
    )
    shared = next(
        require_object(row, "row")
        for row in predicates
        if str(require_object(row, "row")["predicate_id"]).endswith(
            "software_managed_shared_memory_route_present"
        )
    )
    vector = next(
        require_object(row, "row")
        for row in predicates
        if str(require_object(row, "row")["predicate_id"]).endswith(
            "vector_instruction_route_present"
        )
    )
    if fault == "value-mismatch":
        vector["predicate_value"] = False
    elif fault == "pointer-borrow":
        shared["predicate_value"] = True
        require_object(shared["evidence_reference"], "ref")["evidence_json_pointer"] = (
            "/provider_predicates/1/predicate_value"
        )
    elif fault == "tampered-digest":
        require_object(vector["evidence_reference"], "ref")["evidence_sha256"] = "b" * 64
    elif fault == "foreign-device":
        vector["device_id"] = "hip_gpu_other"
    elif fault == "duplicate-id":
        predicates.append(copy.deepcopy(vector))
    elif fault == "omitted-from-report":
        predicates.remove(vector)
    else:
        vector["predicate_value"] = "not_claimed"
        vector["evidence_reference"] = None
        vector["missing_proof"] = "synthetic missing proof"
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: provider predicate corruption or omission fails closed.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        pytest.param("missing-topology", "BENCH_SCHEMA_TYPE", id="missing-topology"),
        pytest.param(
            "reported-value-mismatch", "BENCH_ROUTE_CAPABILITY", id="reported-value-mismatch"
        ),
        pytest.param(
            "reported-borrowed-slot", "BENCH_ROUTE_CAPABILITY", id="reported-borrowed-slot"
        ),
        pytest.param(
            "reported-tampered-digest", "BENCH_ROUTE_CAPABILITY", id="reported-tampered-digest"
        ),
        pytest.param(
            "not-exposed-wrong-state", "BENCH_ROUTE_CAPABILITY", id="not-exposed-wrong-state"
        ),
        pytest.param(
            "not-exposed-wrong-reason", "BENCH_ROUTE_CAPABILITY", id="not-exposed-wrong-reason"
        ),
        pytest.param(
            "not-applicable-true-predicate",
            "BENCH_ROUTE_CAPABILITY",
            id="not-applicable-true-predicate",
        ),
        pytest.param(
            "not-applicable-wrong-predicate",
            "BENCH_ROUTE_CAPABILITY",
            id="not-applicable-wrong-predicate",
        ),
    ],
)
def test_should_reject_unjoined_topology_slot_when_route_evidence_differs(
    fault: str, code: str
) -> None:
    # Given: a valid cpp_hip fixture with one corrupted or unjoined topology slot.
    report, evidence, output, execution = route_fixture(CPP_HIP)
    device = require_object(
        require_array(require_object(report["capabilities"], "caps")["device_rows"], "devices")[0],
        "device",
    )
    topology = require_object(device["topology"], "topology")
    l1_capacity = require_object(
        require_object(require_object(topology["cache_hierarchy"], "ch")["l1"], "l1")["capacity"],
        "cap",
    )
    if fault == "missing-topology":
        device.pop("topology")
    elif fault == "reported-value-mismatch":
        require_object(topology["compute_unit_count"], "cu")["value"] = "99"
    elif fault == "reported-borrowed-slot":
        cu = require_object(topology["compute_unit_count"], "cu")
        cu["value"] = "32"
        require_object(cu["provenance"], "prov")["evidence_json_pointer"] = (
            "/topology_queries/1/value"
        )
    elif fault == "reported-tampered-digest":
        require_object(require_object(topology["compute_unit_count"], "cu")["provenance"], "prov")[
            "evidence_sha256"
        ] = "b" * 64
    elif fault == "not-exposed-wrong-state":
        require_object(l1_capacity["non_exposure_evidence"], "ref")["evidence_json_pointer"] = (
            "/topology_queries/0/query_result"
        )
    elif fault == "not-exposed-wrong-reason":
        l1_capacity["reason_code"] = "different_reason_code"
    elif fault == "not-applicable-true-predicate":
        topology["wave_width"] = {
            "slot_state": "not_applicable",
            "reason_code": "vector_instruction_route_not_supported",
            "route_predicate": {
                "predicate_id": f"{CPP_HIP.prefix}.vector_instruction_route_present",
                "predicate_value": False,
            },
        }
    else:
        require_object(topology["shared_memory_size"], "sm")["route_predicate"] = {
            "predicate_id": f"{CPP_HIP.prefix}.vector_instruction_route_present",
            "predicate_value": False,
        }
    # When: route capability answers are verified.
    with pytest.raises(BenchmarkError) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: unjoined topology claims fail closed.
    assert failure.value.code == code


@pytest.mark.parametrize(
    ("spec", "resident"),
    [
        pytest.param(CPP_HIP, False, id="cpp-hip"),
        pytest.param(CPP_KOKKOS, False, id="cpp-kokkos-25"),
        pytest.param(JAX, False, id="python-jax"),
        pytest.param(IREE, False, id="python-iree"),
        pytest.param(TRITON, False, id="python-triton"),
        pytest.param(JULIA_HOST, False, id="julia-openblas-47"),
        pytest.param(JULIA_HOST, True, id="julia-openblas-resident-47"),
        pytest.param(REACTANT, False, id="julia-reactant-rocm-47"),
        pytest.param(REACTANT_CPU, False, id="julia-reactant-cpu-47"),
        pytest.param(RUST_EDU, False, id="rust-educational-25"),
        pytest.param(RUST_CUBECL, False, id="rust-cubecl-25"),
        pytest.param(MOJO_GPU, False, id="mojo-gpu"),
    ],
)
def test_should_accept_valid_route_evidence_when_all_bindings_and_rosters_join(
    spec: RouteSpec, resident: bool
) -> None:
    # Given: a complete, valid capability fixture for one non-.NET route family.
    report, evidence, output, execution = route_fixture(spec, with_resident_forward=resident)
    # When: cross-family route capability verification inspects all bindings and rosters.
    verify_route_capability_answers(report, evidence, output, execution)
    # Then: valid evidence passes without error and preserves its route device row.
    devices = require_array(
        require_object(report["capabilities"], "caps")["device_rows"], "devices"
    )
    assert len(devices) == 1
