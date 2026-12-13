"""Fail-closed capability controls for non-exposure, route contracts, and predicate shapes."""

from __future__ import annotations

import copy

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_admission import verify_route_capability_answers

from capability_admission.capability_evidence_fixture_support import (
    CPP_HIP,
    JAX,
    rebind_evidence,
    route_fixture,
)


def _device_row(report: JsonObject) -> JsonObject:
    return require_object(
        require_array(require_object(report["capabilities"], "caps")["device_rows"], "devices")[0],
        "device",
    )


def test_should_reject_synthetic_non_exposure_pointer_when_topology_is_verified() -> None:
    # Given: a cpp_hip fixture pointing l1.capacity non_exposure_evidence at synthetic_non_exposure
    # with a bare "not_exposed" string and no bound reason_code.
    report, evidence, _output, execution = route_fixture(CPP_HIP)
    evidence["synthetic_non_exposure"] = {"cache_hierarchy.l1.capacity": "not_exposed"}
    output = rebind_evidence(report, evidence, assessment_mode="self_hash")
    topology = require_object(_device_row(report)["topology"], "topology")
    l1_cap = require_object(
        require_object(require_object(topology["cache_hierarchy"], "ch")["l1"], "l1")["capacity"],
        "cap",
    )
    l1_cap["reason_code"] = "forged_reason_without_evidence"
    require_object(l1_cap["non_exposure_evidence"], "ref")["evidence_json_pointer"] = (
        "/synthetic_non_exposure/cache_hierarchy.l1.capacity"
    )
    # When: route capability answers are verified.
    with pytest.raises(
        BenchmarkError, match="topology non-exposure points to another fact"
    ) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: synthetic_non_exposure is refused fail-closed.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


def _rebind_reference(ref: JsonObject, new_key: JsonObject, output: JsonObject) -> None:
    ref["executed_device_identity"] = copy.deepcopy(new_key)
    ref["evidence_byte_count"] = output["byte_count"]
    ref["evidence_sha256"] = output["sha256"]


def _unregistered_route_fixture(
    *, with_assessment_identity: bool
) -> tuple[JsonObject, JsonObject, JsonObject, JsonObject]:
    report, evidence, _output, execution = route_fixture(JAX)
    old_prefix = ".".join(
        str(execution[name]) for name in ("engine_id", "backend_id", "provider_id")
    )
    execution = execution | {
        "engine_id": "unregistered_engine",
        "backend_id": "unregistered_backend",
    }
    new_prefix = ".".join(
        str(execution[name]) for name in ("engine_id", "backend_id", "provider_id")
    )
    new_key = require_object(evidence["device_key"], "dk") | {
        "engine_id": "unregistered_engine",
        "backend_id": "unregistered_backend",
    }
    evidence["device_key"] = copy.deepcopy(new_key)
    for row in require_array(evidence["provider_predicates"], "provider predicates"):
        item = require_object(row, "row")
        item["predicate_id"] = str(item["predicate_id"]).replace(old_prefix, new_prefix, 1)
    evidence.pop("assessment_identity", None)
    if with_assessment_identity:
        evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))
    payload = canonical_json_bytes(evidence)
    output: JsonObject = {
        "path": "outputs/capability.json",
        "media_type": "application/json",
        "byte_count": str(len(payload)),
        "sha256": sha256_bytes(payload),
    }
    device = _device_row(report)
    device.update(new_key)
    for row in require_array(
        require_object(report["capabilities"], "caps")["predicate_rows"], "predicates"
    ):
        item = require_object(row, "row")
        item.update(new_key)
        item["predicate_id"] = str(item["predicate_id"]).replace(old_prefix, new_prefix, 1)
        if item["evidence_reference"] is not None:
            _rebind_reference(require_object(item["evidence_reference"], "ref"), new_key, output)
    topology = require_object(device["topology"], "topology")
    for name in ("compute_unit_count", "wave_width", "shared_memory_size"):
        slot = require_object(topology[name], name)
        if slot["slot_state"] == "not_applicable":
            pred = require_object(slot["route_predicate"], "route_predicate")
            pred["predicate_id"] = str(pred["predicate_id"]).replace(old_prefix, new_prefix, 1)
        elif slot["slot_state"] == "reported":
            _rebind_reference(require_object(slot["provenance"], "prov"), new_key, output)
    cache = require_object(topology["cache_hierarchy"], "ch")
    for level in ("l1", "l2", "llc"):
        level_obj = require_object(cache[level], level)
        for field in ("capacity", "line_size"):
            _rebind_reference(
                require_object(
                    require_object(level_obj[field], field)["non_exposure_evidence"], "ref"
                ),
                new_key,
                output,
            )
    return report, evidence, output, execution


@pytest.mark.parametrize(
    "with_assessment_identity",
    [
        pytest.param(True, id="with-valid-self-hash"),
        pytest.param(False, id="without-assessment-identity"),
    ],
)
def test_should_reject_unregistered_route_contract_when_evidence_format_is_verified(
    with_assessment_identity: bool,
) -> None:
    # Given: a structurally valid capability fixture whose (engine_id, backend_id) has no contract.
    report, evidence, output, execution = _unregistered_route_fixture(
        with_assessment_identity=with_assessment_identity
    )
    # When: route capability answers verify the unregistered route.
    with pytest.raises(
        BenchmarkError,
        match="capability evidence contract is unregistered for route "
        "unregistered_engine:unregistered_backend",
    ) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: routes absent from ROUTE_CONTRACTS fail closed instead of passing on self-hash alone.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    ("field", "value", "code", "message"),
    [
        pytest.param(
            "predicate_id",
            123,
            "BENCH_SCHEMA_TYPE",
            "top-level evidence predicate id must be a nonempty string",
            id="predicate-id-int",
        ),
        pytest.param(
            "predicate_id",
            None,
            "BENCH_SCHEMA_TYPE",
            "top-level evidence predicate id must be a nonempty string",
            id="predicate-id-null",
        ),
        pytest.param(
            "predicate_id",
            ["python_jax.cpu_jax.jax.bf16.type_present"],
            "BENCH_SCHEMA_TYPE",
            "top-level evidence predicate id must be a nonempty string",
            id="predicate-id-list",
        ),
        pytest.param(
            "predicate_id",
            True,
            "BENCH_SCHEMA_TYPE",
            "top-level evidence predicate id must be a nonempty string",
            id="predicate-id-bool",
        ),
        pytest.param(
            "predicate_id",
            "",
            "BENCH_SCHEMA_TYPE",
            "top-level evidence predicate id must be a nonempty string",
            id="predicate-id-empty",
        ),
        pytest.param(
            "predicate_id",
            "   ",
            "BENCH_ROUTE_CAPABILITY",
            "top-level evidence predicate id is blank",
            id="predicate-id-blank",
        ),
        pytest.param(
            "predicate_values",
            [
                {
                    "predicate_id": "python_jax.cpu_jax.jax.bf16.type_present",
                    "predicate_value": False,
                }
            ],
            "BENCH_SCHEMA_TYPE",
            "evidence predicate_values must be an object",
            id="predicate-values-list",
        ),
        pytest.param(
            "predicate_values",
            "not-an-object",
            "BENCH_SCHEMA_TYPE",
            "evidence predicate_values must be an object",
            id="predicate-values-string",
        ),
        pytest.param(
            "predicate_values",
            None,
            "BENCH_SCHEMA_TYPE",
            "evidence predicate_values must be an object",
            id="predicate-values-null",
        ),
    ],
)
def test_should_reject_malformed_predicate_fields_when_evidence_predicates_are_parsed(
    field: str, value: JsonValue, code: str, message: str
) -> None:
    # Given: a valid JAX capability fixture with a non-string predicate_id or non-object
    # predicate_values that would otherwise skip the evidence-to-report join.
    report, evidence, _output, execution = route_fixture(JAX)
    evidence[field] = value
    if field == "predicate_id":
        evidence["predicate_value"] = False
    output = rebind_evidence(report, evidence, assessment_mode="self_hash")
    # When: route capability answers inspect evidence predicates.
    with pytest.raises(BenchmarkError, match=message) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: malformed top-level predicate_id or predicate_values fail closed with exact diagnostics.
    assert failure.value.code == code
