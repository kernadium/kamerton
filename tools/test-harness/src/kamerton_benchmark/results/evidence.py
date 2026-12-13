"""Hardware-free retained capability-evidence authentication."""

from __future__ import annotations

from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
    require_string,
    resolve_json_pointer,
    validate_public_document,
)
from ..runtime.dotnet_adapters import dotnet_adapter
from ..runtime.registry import capability_reference_matches, verify_capability_scope

_CAPABILITY_ROUTE = "dotnet_educational.cpu_scalar.project_owned_scalar"
_OPTIMIZED_PROVIDER_COUNT = 3
_CAPABILITY_PREDICATE_POINTERS = {
    _CAPABILITY_ROUTE + ".execution_environment_strict_scalar_semantics": "/predicate_value",
    _CAPABILITY_ROUTE
    + ".software_managed_shared_memory_route_present": "/provider_predicates/0/predicate_value",
    _CAPABILITY_ROUTE
    + ".vector_instruction_route_present": "/provider_predicates/1/predicate_value",
    **{
        f"{_CAPABILITY_ROUTE}.{dtype}.{field}": f"/dtype_predicates/{index}/{field}"
        for index, dtype in enumerate(("bf16", "fp32"))
        for field in ("type_present", "library_accelerated", "native_matrix_core_on_this_device")
    },
}
_TOPOLOGY_SLOTS = (
    ("compute_unit_count",),
    ("cache_hierarchy", "l1", "capacity"),
    ("cache_hierarchy", "l1", "line_size"),
    ("cache_hierarchy", "l2", "capacity"),
    ("cache_hierarchy", "l2", "line_size"),
    ("cache_hierarchy", "llc", "capacity"),
    ("cache_hierarchy", "llc", "line_size"),
)


def verify_resident_forward_rows(capabilities: JsonObject, evidence: JsonObject) -> None:
    """Join every engine's resident rows to authenticated evidence, including absence."""
    if capabilities.get("resident_forward_sequence") != evidence.get("resident_forward_sequence"):
        raise BenchmarkError(
            "BENCH_ENGINE_EVIDENCE", "resident forward report/evidence rows differ"
        )


def verify_dotnet_capabilities(
    request: JsonObject,
    report: JsonObject,
    evidence: JsonObject,
    output: JsonObject,
    binding: JsonObject,
) -> None:
    """Validate public .NET capability evidence schema and verify native capability rows."""
    validate_public_document(
        Path(__file__).resolve().parents[5], "cell-artifact-manifest.schema.json", evidence
    )
    if evidence.get("schema") != "kamerton.dotnet_capability_evidence/v1":
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability evidence schema differs")
    execution = require_object(report["resolved_execution"], "resolved execution")
    adapter = dotnet_adapter(require_string(execution["engine_id"], "engine id"))
    scope: JsonObject = {
        "binding": {
            "engine_id": binding["engine_id"],
            "backend_id": execution["backend_id"],
            adapter.assembly_field: binding["producer_identity_sha256"],
        }
    }
    device, producer = verify_capability_scope(scope, request, report, evidence)
    verify_capability_rows(report, evidence, output, device, producer)


def verify_capability_rows(
    report: JsonObject,
    evidence: JsonObject,
    output: JsonObject,
    device: JsonObject,
    producer: str,
) -> None:
    pointers = _predicate_pointers(device)
    optimized = device.get("engine_id") == "dotnet_optimized"
    capabilities = require_object(report["capabilities"], "capabilities")
    devices = require_array(capabilities["device_rows"], "capability devices")
    if len(devices) != 1:
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability device denominator differs")
    device_row = require_object(devices[0], "capability device")
    dtypes = [
        require_object(value, "capability dtype")
        for value in require_array(evidence["dtype_predicates"], "capability dtypes")
    ]
    providers = [
        require_object(value, "provider predicate")
        for value in require_array(evidence["provider_predicates"], "provider predicates")
    ]
    provider_ids = [
        predicate_id
        for predicate_id, pointer in pointers.items()
        if pointer.startswith("/provider_predicates/")
    ]
    provider_values = [row.get("predicate_value") for row in providers]
    valid_provider_values = (
        len(provider_values) == _OPTIMIZED_PROVIDER_COUNT
        and all(isinstance(value, bool) for value in provider_values)
        and provider_values[1] is False
        and provider_values[2]
        is require_object(evidence.get("vector_route"), "vector route").get("present")
        if optimized
        else provider_values == [False, False]
    )
    if (
        any(device_row.get(field) != value for field, value in device.items())
        or device_row["dtype_capabilities"] != dtypes
        or (not optimized and device_row["instruction_routes"] != [])
        or [row["dtype"] for row in dtypes] != ["bf16", "fp32"]
        or (
            not optimized
            and evidence["predicate_id"]
            != next(key for key, pointer in pointers.items() if pointer == "/predicate_value")
        )
        or not valid_provider_values
        or providers
        != [
            {"predicate_id": predicate_id, "predicate_value": value}
            for predicate_id, value in zip(provider_ids, provider_values, strict=True)
        ]
    ):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability device row differs")
    predicates = [
        require_object(value, "capability predicate")
        for value in require_array(capabilities["predicate_rows"], "capability predicates")
    ]
    predicate_ids = [require_string(row["predicate_id"], "predicate id") for row in predicates]
    if predicate_ids != sorted(pointers):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability predicate denominator differs")
    for row in predicates:
        _verify_capability_predicate(row, evidence, output, device, producer)
    _verify_capability_topology(device_row, evidence, output, device, producer)
    if optimized:
        _verify_vector_route(device_row, evidence, output, device, producer)


def _predicate_pointers(device: JsonObject) -> dict[str, str]:
    adapter = dotnet_adapter(require_string(device.get("engine_id"), "evidence engine"))
    if any(
        device.get(field) != value
        for field, value in (
            ("backend_id", adapter.backend_id),
            ("provider_id", adapter.provider_id),
        )
    ):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability adapter route differs")
    if adapter.engine_id == "dotnet_educational":
        return _CAPABILITY_PREDICATE_POINTERS
    route = adapter.provider_route
    return {
        route + ".execution_environment_strict_scalar_semantics": (
            "/provider_predicates/0/predicate_value"
        ),
        route
        + ".software_managed_shared_memory_route_present": "/provider_predicates/1/predicate_value",
        route + ".vector_instruction_route_present": "/provider_predicates/2/predicate_value",
        **{
            f"{route}.{dtype}.{field}": f"/dtype_predicates/{index}/{field}"
            for index, dtype in enumerate(("bf16", "fp32"))
            for field in (
                "type_present",
                "library_accelerated",
                "native_matrix_core_on_this_device",
            )
        },
    }


def _verify_capability_predicate(
    row: JsonObject,
    evidence: JsonObject,
    output: JsonObject,
    device: JsonObject,
    producer: str,
) -> None:
    predicate_id = require_string(row["predicate_id"], "predicate id")
    pointer = _predicate_pointers(device)[predicate_id]
    value = row["predicate_value"]
    if any(row.get(field) != expected for field, expected in device.items()):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability predicate device differs")
    if value == "not_claimed":
        proof = require_string(row.get("missing_proof"), "missing proof")
        if (
            not pointer.startswith("/dtype_predicates/")
            or row.get("evidence_reference") is not None
            or not proof.strip()
            or resolve_json_pointer(evidence, pointer) != value
        ):
            raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "unclaimed capability proof differs")
        return
    if not isinstance(value, bool) or "missing_proof" in row:
        raise BenchmarkError(
            "BENCH_ENGINE_EVIDENCE", "proven capability must be boolean with proof"
        )
    reference = require_object(row["evidence_reference"], "predicate evidence")
    optimized = device.get("engine_id") == "dotnet_optimized"
    if pointer.startswith("/provider_predicates/") and (
        not optimized or pointer == "/provider_predicates/1/predicate_value"
    ):
        scope: JsonObject = {
            "capability_predicate": {"predicate_id": predicate_id, "predicate_value": value},
            "provenance_class": "compile_target",
            "target_identity": device["target_identity"],
        }
    else:
        query_id = (
            evidence["assessment_identity"]
            if pointer == "/predicate_value"
            else (require_string(device["engine_id"], "engine") + ".runtime_query." + predicate_id)
        )
        scope = {
            "executed_device_identity": device,
            "provenance_class": "runtime_query",
            "query_id": query_id,
        }
    if (
        not capability_reference_matches(reference, output, producer, pointer, scope)
        or resolve_json_pointer(evidence, pointer) is not value
    ):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability predicate evidence differs")


def _verify_capability_topology(
    device_row: JsonObject,
    evidence: JsonObject,
    output: JsonObject,
    device: JsonObject,
    producer: str,
) -> None:
    topology = require_object(device_row["topology"], "capability topology")
    queries = require_array(evidence["topology_queries"], "topology queries")
    if len(queries) != len(_TOPOLOGY_SLOTS):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "topology denominator differs")
    for index, path in enumerate(_TOPOLOGY_SLOTS):
        slot = topology
        for component in path:
            slot = require_object(slot[component], "topology slot")
        reference = require_object(slot.get("non_exposure_evidence"), "topology evidence")
        pointer = f"/topology_queries/{index}/query_result"
        query = require_object(queries[index], "topology query")
        fact_id = ".".join(path)
        scope: JsonObject = {
            "executed_device_identity": device,
            "provenance_class": "runtime_query",
            "query_id": require_string(device["engine_id"], "engine")
            + ".runtime_query.topology."
            + fact_id,
        }
        if (
            slot["slot_state"] != "not_exposed"
            or slot.get("reason_code") != "runtime_query_not_exposed"
            or query
            != {
                "fact_id": fact_id,
                "query_result": "not_exposed",
                "reason_code": "runtime_query_not_exposed",
            }
            or not capability_reference_matches(reference, output, producer, pointer, scope)
            or resolve_json_pointer(evidence, pointer) != "not_exposed"
        ):
            raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "topology evidence differs")
    providers = require_array(evidence["provider_predicates"], "provider predicates")
    optimized = device.get("engine_id") == "dotnet_optimized"
    not_applicable = [
        (
            "shared_memory_size",
            1 if optimized else 0,
            "software_managed_shared_memory_route_not_supported",
        )
    ]
    if (
        not optimized
        or require_object(evidence.get("vector_route"), "vector route").get("present") is False
    ):
        not_applicable.append(
            ("wave_width", 2 if optimized else 1, "vector_instruction_route_not_supported")
        )
    for name, index, reason in not_applicable:
        slot = require_object(topology[name], "not-applicable topology")
        if (
            slot.get("slot_state") != "not_applicable"
            or slot.get("reason_code") != reason
            or slot.get("route_predicate") != providers[index]
        ):
            raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "topology predicate differs")


def _verify_vector_route(
    device_row: JsonObject,
    evidence: JsonObject,
    output: JsonObject,
    device: JsonObject,
    producer: str,
) -> None:
    vector = require_object(evidence.get("vector_route"), "vector route")
    routes = require_array(device_row.get("instruction_routes"), "instruction routes")
    if vector.get("present") is False:
        if vector != {"present": False} or routes:
            raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "absent vector route claims instructions")
        return
    if vector.get("present") is not True or len(routes) > 1:
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "vector route denominator differs")
    route = require_object(routes[0], "instruction route") if routes else None
    wave = require_object(
        require_object(device_row["topology"], "topology")["wave_width"], "wave width"
    )
    lane_count = require_string(vector.get("lane_count"), "vector lane count")
    chunks = require_string(vector.get("executed_vector_chunk_count"), "vector chunks")
    if (
        not lane_count.isascii()
        or not lane_count.isdecimal()
        or int(lane_count) <= 1
        or not chunks.isascii()
        or not chunks.isdecimal()
        or int(chunks) <= 0
        or vector.get("executed_operation_id") != "simd_add"
        or wave.get("slot_state") != "reported"
        or wave.get("value") != lane_count
        or any(
            wave.get(field) is not None
            for field in ("reason_code", "route_predicate", "non_exposure_evidence")
        )
        or not require_string(vector.get("instruction_mechanism"), "instruction mechanism")
    ):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "vector observation differs")
    scope: JsonObject = {
        "executed_device_identity": device,
        "provenance_class": "runtime_query",
        "query_id": "dotnet_optimized.runtime_query.vector_lane_count",
    }
    if not capability_reference_matches(
        require_object(wave.get("provenance"), "wave provenance"),
        output,
        producer,
        "/vector_route/lane_count",
        scope,
    ):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "wave-width provenance differs")
    if route is not None:
        _verify_vector_tiles(route, device_row, vector)


def _verify_vector_tiles(route: JsonObject, device_row: JsonObject, vector: JsonObject) -> None:
    if (
        route.get("claimed") is not True
        or route.get("dtype") != "fp32"
        or route.get("mechanism_kind") != "vector"
        or route.get("instruction_mechanism") != vector["instruction_mechanism"]
    ):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "vector observation differs")
    dtypes = [
        require_object(value, "dtype")
        for value in require_array(device_row["dtype_capabilities"], "dtypes")
    ]
    matrix = [value for value in dtypes if value["dtype"] == "fp32"]
    if len(matrix) != 1 or matrix[0]["native_matrix_core_on_this_device"] is not False:
        raise BenchmarkError(
            "BENCH_ENGINE_EVIDENCE", "unproved matrix applicability cannot claim vector tiles"
        )
    tile = require_object(route.get("native_matrix_tile_shapes"), "matrix tile slot")
    if (
        tile.get("slot_state") != "not_applicable"
        or tile.get("reason_code") != "native_matrix_core_not_supported_on_this_device"
        or tile.get("route_predicate")
        != {
            "predicate_id": (
                "dotnet_optimized.cpu_simd.project_owned_simd."
                "fp32.native_matrix_core_on_this_device"
            ),
            "predicate_value": False,
        }
        or any(
            tile.get(field) is not None
            for field in ("value", "provenance", "non_exposure_evidence")
        )
    ):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "vector matrix tile claim differs")


__all__ = [
    "verify_capability_rows",
    "verify_dotnet_capabilities",
    "verify_resident_forward_rows",
]
