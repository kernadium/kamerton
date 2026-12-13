"""Synthetic dotnet_optimized ordinary capability records; no runtime or numerical evidence."""

from __future__ import annotations

import hashlib
import json

from benchmark_fake_engine import fake_capability_fixture, render_fake_engine
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
)

_ROUTE = "dotnet_optimized.cpu_simd.project_owned_simd"
_PROVIDER_KINDS = (
    "execution_environment_strict_scalar_semantics",
    "software_managed_shared_memory_route_present",
    "vector_instruction_route_present",
)


def optimized_capability_fixture(*, lanes: int | None) -> tuple[JsonObject, JsonObject]:
    """Match dotnet_optimized's existing provider ordering and observed-vector report shape."""
    capabilities, original = fake_capability_fixture()
    capabilities = _remap(capabilities)
    evidence = _remap(original)
    residency = require_array(capabilities["training_state_residency"], "residency")
    residency.sort(
        key=lambda row: hashlib.sha256(
            canonical_json_bytes(require_object(row, "row")["resolved_execution"])
        ).hexdigest()
    )
    vector = _prepare_optimized_evidence(evidence, lanes)
    producer = str(evidence["producer_identity_sha256"])
    output: JsonObject = {
        "byte_count": str(len(canonical_json_bytes(evidence))),
        "contract_id": "kamerton:engine_protocol:1.0",
        "media_type": "application/json",
        "name": "capability_evidence",
        "path": "outputs/capability.json",
        "sha256": hashlib.sha256(canonical_json_bytes(evidence)).hexdigest(),
    }
    device = require_object(evidence["device_key"], "device")
    capabilities["predicate_rows"] = _optimized_predicate_rows(evidence, output, producer, device)
    device_row = require_object(require_array(capabilities["device_rows"], "devices")[0], "device")
    topology = require_object(device_row["topology"], "topology")
    _replace_topology_references(topology, output, producer)
    shared = require_object(topology["shared_memory_size"], "shared")
    shared["route_predicate"] = {
        "predicate_id": _ROUTE + "." + _PROVIDER_KINDS[1],
        "predicate_value": False,
    }
    device_row["instruction_routes"] = []
    wave = require_object(topology["wave_width"], "wave")
    if lanes is None:
        wave["route_predicate"] = {
            "predicate_id": _ROUTE + "." + _PROVIDER_KINDS[2],
            "predicate_value": False,
        }
    else:
        topology["wave_width"] = {
            "slot_state": "reported",
            "value": str(lanes),
            "provenance": _reference(
                output,
                producer,
                "/vector_route/lane_count",
                device,
                "dotnet_optimized.runtime_query.vector_lane_count",
            ),
        }
        device_row["instruction_routes"] = [
            {
                "dtype": "fp32",
                "instruction_mechanism": vector["instruction_mechanism"],
                "mechanism_kind": "vector",
                "claimed": True,
                "native_matrix_tile_shapes": {
                    "slot_state": "not_applicable",
                    "reason_code": "native_matrix_core_not_supported_on_this_device",
                    "route_predicate": {
                        "predicate_id": _ROUTE + ".fp32.native_matrix_core_on_this_device",
                        "predicate_value": False,
                    },
                },
            }
        ]
    return capabilities, evidence


def _prepare_optimized_evidence(evidence: JsonObject, lanes: int | None) -> JsonObject:
    for key in (
        "assessment_identity",
        "battery_revision",
        "executed_runtime_identity",
        "fixture_identity",
        "predicate_id",
        "predicate_value",
        "witness_results",
    ):
        evidence.pop(key)
    evidence["strict_scalar"] = {
        "battery_revision": "fake_battery_v1",
        "executed_runtime_identity": "fake-runtime",
        "fixture_sha256": "0" * 64,
        "observed_bits": [],
    }
    evidence["provider_predicates"] = [
        {"predicate_id": _ROUTE + "." + kind, "predicate_value": value}
        for kind, value in zip(_PROVIDER_KINDS, (True, False, lanes is not None), strict=True)
    ]
    vector: JsonObject = {"present": lanes is not None}
    if lanes is not None:
        vector.update(
            executed_operation_id="simd_add",
            executed_vector_chunk_count="1",
            instruction_mechanism=f"fake_vector_{lanes}",
            lane_count=str(lanes),
        )
    evidence["vector_route"] = vector
    return vector


def _optimized_predicate_rows(
    evidence: JsonObject, output: JsonObject, producer: str, device: JsonObject
) -> list[JsonValue]:
    pointers = {
        _ROUTE + "." + kind: f"/provider_predicates/{index}/predicate_value"
        for index, kind in enumerate(_PROVIDER_KINDS)
    }
    pointers.update(
        {
            f"{_ROUTE}.{dtype}.{field}": f"/dtype_predicates/{index}/{field}"
            for index, dtype in enumerate(("bf16", "fp32"))
            for field in (
                "type_present",
                "library_accelerated",
                "native_matrix_core_on_this_device",
            )
        }
    )
    rows: list[JsonValue] = []
    for predicate_id, pointer in sorted(pointers.items()):
        value = _pointer(evidence, pointer)
        reference = _reference(
            output, producer, pointer, device, "dotnet_optimized.runtime_query." + predicate_id
        )
        if pointer == "/provider_predicates/1/predicate_value":
            reference.pop("executed_device_identity")
            reference.pop("query_id")
            reference.update(
                provenance_class="compile_target",
                target_identity=device["target_identity"],
                capability_predicate={"predicate_id": predicate_id, "predicate_value": value},
            )
        rows.append(
            {
                **device,
                "predicate_id": predicate_id,
                "predicate_value": value,
                "evidence_reference": reference,
            }
        )
    return rows


def optimized_fake_source(*, lanes: int | None = 16) -> str:
    """Use the same bounded fake executable for optimized capability and training controls."""
    capabilities, evidence = optimized_capability_fixture(lanes=lanes)
    return render_fake_engine(capabilities, evidence)


def _remap(document: JsonObject) -> JsonObject:
    text = json.dumps(document).replace("dotnet_educational", "dotnet_optimized")
    return require_object(
        json.loads(
            text.replace("cpu_scalar", "cpu_simd").replace(
                "project_owned_scalar", "project_owned_simd"
            )
        ),
        "fixture",
    )


def _pointer(document: JsonObject, pointer: str) -> JsonValue:
    current: JsonValue = document
    for part in pointer.removeprefix("/").split("/"):
        current = (
            current[int(part)]
            if isinstance(current, list)
            else require_object(current, "pointer")[part]
        )
    return current


def _reference(
    output: JsonObject, producer: str, pointer: str, device: JsonObject, query: str
) -> JsonObject:
    return {
        "evidence_path": output["path"],
        "evidence_media_type": output["media_type"],
        "evidence_byte_count": output["byte_count"],
        "evidence_sha256": output["sha256"],
        "evidence_json_pointer": pointer,
        "producer_identity_sha256": producer,
        "producer_exit_code": 0,
        "producer_argv": [
            "kamerton-engine-dotnet_optimized",
            "capabilities",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ],
        "provenance_class": "runtime_query",
        "executed_device_identity": device,
        "query_id": query,
    }


def _replace_topology_references(document: JsonObject, output: JsonObject, producer: str) -> None:
    for value in document.values():
        if isinstance(value, dict):
            if "evidence_path" in value:
                value.update(
                    evidence_sha256=output["sha256"],
                    evidence_byte_count=output["byte_count"],
                    producer_identity_sha256=producer,
                )
            else:
                _replace_topology_references(value, output, producer)
