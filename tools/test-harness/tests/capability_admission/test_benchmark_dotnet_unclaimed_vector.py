"""Unproved matrix applicability omits optional tiles, not observed SIMD facts."""

from __future__ import annotations

import copy

import pytest
from benchmark_optimized_fake import optimized_capability_fixture
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.results.evidence import verify_capability_rows


def _fixture() -> tuple[JsonObject, JsonObject, JsonObject, JsonObject]:
    capabilities, evidence = optimized_capability_fixture(lanes=16)
    device = require_object(require_array(capabilities["device_rows"], "devices")[0], "device")
    device["instruction_routes"] = []
    for rows in (device["dtype_capabilities"], evidence["dtype_predicates"]):
        for value in require_array(rows, "dtypes"):
            require_object(value, "dtype")["native_matrix_core_on_this_device"] = "not_claimed"
    for value in require_array(capabilities["predicate_rows"], "predicates"):
        row = require_object(value, "predicate")
        if str(row["predicate_id"]).endswith(".native_matrix_core_on_this_device"):
            row.update(
                predicate_value="not_claimed",
                evidence_reference=None,
                missing_proof="SYNTHETIC fixture lacks bound matrix non-use proof",
            )
    output: JsonObject = {"path": "outputs/capability.json", "media_type": "application/json"}
    _rebind(capabilities, evidence, output)
    return capabilities, evidence, output, device


def _rebind(capabilities: JsonObject, evidence: JsonObject, output: JsonObject) -> None:
    payload = canonical_json_bytes(evidence)
    output.update(byte_count=str(len(payload)), sha256=sha256_bytes(payload))
    _rebind_references(capabilities, output)


def _rebind_references(value: JsonValue, output: JsonObject) -> None:
    if isinstance(value, dict):
        if "evidence_path" in value:
            value.update(evidence_sha256=output["sha256"], evidence_byte_count=output["byte_count"])
        else:
            for item in value.values():
                _rebind_references(item, output)
    elif isinstance(value, list):
        for item in value:
            _rebind_references(item, output)


def _verify(capabilities: JsonObject, evidence: JsonObject, output: JsonObject) -> None:
    verify_capability_rows(
        {"capabilities": capabilities},
        evidence,
        output,
        require_object(evidence["device_key"], "device"),
        str(evidence["producer_identity_sha256"]),
    )


def test_should_preserve_observed_vector_facts_when_matrix_instruction_proof_is_missing() -> None:
    # Given: the synthetic optimized denominator, actual vector fields and unknown matrix answers.
    capabilities, evidence, output, device = _fixture()
    # When: the ordinary capability reader authenticates every proof and the optional-row omission.
    _verify(capabilities, evidence, output)
    # Then: missing proof creates no matrix tile claim, without erasing observed vector facts.
    assert device["instruction_routes"] == []
    assert require_object(evidence["vector_route"], "vector")["executed_vector_chunk_count"] == "1"
    assert (
        require_object(require_object(device["topology"], "topology")["wave_width"], "wave")[
            "value"
        ]
        == "16"
    )
    assert all(
        require_object(row, "dtype")["native_matrix_core_on_this_device"] == "not_claimed"
        for row in require_array(device["dtype_capabilities"], "dtypes")
    )


@pytest.mark.parametrize(
    ("fault", "message", "code"),
    [
        pytest.param(
            "claim",
            "unproved matrix applicability cannot claim vector tiles",
            "BENCH_ENGINE_EVIDENCE",
            id="unproved-tile-claim",
        ),
        pytest.param(
            "lanes",
            "vector observation differs",
            "BENCH_ENGINE_EVIDENCE",
            id="contradictory-lane-count",
        ),
        pytest.param(
            "chunks",
            "vector observation differs",
            "BENCH_ENGINE_EVIDENCE",
            id="zero-executed-chunks",
        ),
        pytest.param(
            "mechanism",
            "instruction mechanism must be a nonempty string",
            "BENCH_SCHEMA_TYPE",
            id="absent-mechanism",
        ),
    ],
)
def test_should_reject_invented_vector_facts_when_optional_instruction_rows_are_omitted(
    fault: str,
    message: str,
    code: str,
) -> None:
    # Given: a known-good unknown-matrix fixture, not a weakened vector validator.
    capabilities, evidence, output, device = _fixture()
    _verify(capabilities, evidence, output)
    if fault == "claim":
        original, _evidence = optimized_capability_fixture(lanes=16)
        original_device = require_object(
            require_array(original["device_rows"], "devices")[0], "device"
        )
        device["instruction_routes"] = copy.deepcopy(original_device["instruction_routes"])
    elif fault == "lanes":
        require_object(require_object(device["topology"], "topology")["wave_width"], "wave")[
            "value"
        ] = "8"
    else:
        require_object(evidence["vector_route"], "vector")[
            "executed_vector_chunk_count" if fault == "chunks" else "instruction_mechanism"
        ] = "0" if fault == "chunks" else ""
        _rebind(capabilities, evidence, output)
    # When: the normal reader sees a fabricated claim or contradictory retained execution fact.
    with pytest.raises(BenchmarkError, match=message) as failure:
        _verify(capabilities, evidence, output)
    # Then: omitting an optional row never removes the actual execution/lane proof checks.
    assert failure.value.code == code
