"""Synthetic route capability evidence fixture builders for multi-family verification tests."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from benchmark_capability_answer_support import (
    synthetic_assessment_predicate,
    synthetic_capability_reference,
)
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)

PRODUCER = "a" * 64
REPORTED_SLOTS = 2
DTYPES = ("bf16", "fp32")
DTYPE_KINDS = ("type_present", "library_accelerated", "native_matrix_core_on_this_device")
TOPOLOGY_SLOTS = (
    "compute_unit_count",
    "wave_width",
    "shared_memory_size",
    *(
        f"cache_hierarchy.{level}.{field}"
        for level in ("l1", "l2", "llc")
        for field in ("capacity", "line_size")
    ),
)
STRICT_SCALAR_V1_WITNESS_IDS: tuple[str, ...] = (
    "binary64_operation_store",
    "binary32_operation_store",
    "plain_multiply_add_binary64",
    "explicit_fused_multiply_add_binary64",
    "plain_square_sum_binary32",
    "explicit_fused_square_sum_binary32",
    "round_to_nearest_even_lower",
    "round_to_nearest_even_upper",
    "divide_one_third",
    "divide_minimum_subnormal_tie_to_zero",
    "divide_minimum_subnormal_tie_to_even",
    "square_root_minimum_subnormal",
    "square_root_below_one",
    "log_minimum_subnormal",
    "log_maximum_subnormal",
    "log_minimum_normal",
    "log_minimum_normal_successor",
    "log_one_half",
    "log_inverse_square_root_two",
    "log_one_predecessor",
    "log_one",
    "log_one_successor",
    "log_two",
    "log_ten_successor",
    "log_maximum_finite",
)
JULIA_STRICT_SCALAR_WITNESS_IDS: tuple[str, ...] = (
    "environment",
    *(f"log32.{index}" for index in range(19)),
    *(f"div32.{index}" for index in range(10)),
    *(f"sqrt32.{index}" for index in range(17)),
)
JULIA_HOST_HASH_FIELDS = (
    "battery_revision",
    "device_key",
    "executed_runtime_identity",
    "fixture_identity",
    "witness_results",
)


@dataclass(frozen=True, slots=True)
class RouteSpec:
    engine_id: str
    backend_id: str
    provider_id: str
    device_id: str
    schema: str | None
    mode: str
    battery_revision: str | None = None

    @property
    def prefix(self) -> str:
        return f"{self.engine_id}.{self.backend_id}.{self.provider_id}"


CPP_HIP = RouteSpec(
    "cpp_hip",
    "rocm_hip",
    "hipblaslt",
    "hip_gpu0",
    "kamerton.cpp_hip_capability_evidence/v1",
    "self_hash",
)
CPP_KOKKOS = RouteSpec(
    "cpp_kokkos",
    "kokkos_hip",
    "project_owned_kokkos",
    "hip_gpu0",
    None,
    "strict_scalar",
    "strict_scalar_semantics_battery_v1",
)
TRITON = RouteSpec(
    "python_triton",
    "gpu_triton",
    "triton",
    "hip_gpu0",
    "kamerton.python_triton_capability_evidence/v1",
    "self_hash",
)
JAX = RouteSpec("python_jax", "gpu_jax", "jax_rocm", "hip_gpu0", None, "self_hash")
IREE = RouteSpec("python_iree", "rocm_hip", "iree_rocm", "hip_gpu0", None, "self_hash")
REACTANT_CPU = RouteSpec(
    "julia",
    "reactant_xla",
    "reactant_project_owned_cpu_optimizer",
    "cpu",
    "kamerton.julia_reactant_capability_evidence/v1",
    "self_hash",
    "julia-strict-scalar-v1",
)
REACTANT = RouteSpec(
    "julia",
    "reactant_xla",
    "reactant_project_owned_optimizer",
    "gfx1151",
    "kamerton.julia_reactant_capability_evidence/v1",
    "self_hash",
    "julia-strict-scalar-v1",
)
JULIA_HOST = RouteSpec(
    "julia",
    "cpu_blas",
    "julia_project_owned_blas",
    "cpu",
    "kamerton.julia_capability_evidence/v1",
    "julia_host",
    "julia-strict-scalar-v1",
)
RUST_EDU = RouteSpec(
    "rust_educational",
    "cpu_scalar",
    "project_owned_scalar",
    "host_cpu",
    "kamerton.rust_capability_evidence/v1",
    "strict_scalar",
    "strict_scalar_semantics_battery_v1",
)
RUST_CUBECL = RouteSpec(
    "rust_cubecl",
    "cubecl_hip",
    "project_owned_cubecl",
    "hip_gpu0",
    "kamerton.rust_cubecl_capability_evidence/v1",
    "strict_scalar",
    "strict_scalar_semantics_battery_v1",
)
MOJO_GPU = RouteSpec("mojo", "gpu_max", "max_gpu", "hip_gpu0", "kamerton.mojo_max_query/v1", "none")


def witness_rows_for(battery_revision: str) -> list[JsonValue]:
    roster = (
        STRICT_SCALAR_V1_WITNESS_IDS
        if battery_revision == "strict_scalar_semantics_battery_v1"
        else JULIA_STRICT_SCALAR_WITNESS_IDS
    )
    return [
        {
            "witness_id": witness_id,
            "expected_bits": "0000000000000001",
            "observed_bits": "0000000000000001",
            "passed": True,
        }
        for witness_id in roster
    ]


def rehash_references(node: JsonValue, output: JsonObject) -> None:
    if isinstance(node, list):
        for item in node:
            rehash_references(item, output)
        return
    if not isinstance(node, dict):
        return
    if "evidence_sha256" in node:
        node["evidence_byte_count"] = output["byte_count"]
        node["evidence_sha256"] = output["sha256"]
    for value in node.values():
        rehash_references(value, output)


def output_for(evidence: JsonObject) -> JsonObject:
    payload = canonical_json_bytes(evidence)
    return {
        "path": "outputs/capability.json",
        "media_type": "application/json",
        "byte_count": str(len(payload)),
        "sha256": sha256_bytes(payload),
    }


def _default_providers(spec: RouteSpec) -> list[JsonValue]:
    providers: list[JsonValue] = [
        {
            "predicate_id": f"{spec.prefix}.software_managed_shared_memory_route_present",
            "predicate_value": False,
        },
        {
            "predicate_id": f"{spec.prefix}.vector_instruction_route_present",
            "predicate_value": True,
        },
        {"predicate_id": f"{spec.prefix}.target_identity_observed", "predicate_value": True},
    ]
    if spec.engine_id == "cpp_kokkos":
        providers.extend(
            [
                {
                    "predicate_id": "cpp_kokkos_kokkos_hip_bf16_route_available",
                    "predicate_value": True,
                },
                {
                    "predicate_id": "cpp_kokkos_kokkos_hip_fp32_route_available",
                    "predicate_value": True,
                },
            ]
        )
    return providers


def _default_topology_queries() -> list[JsonValue]:
    queries: list[JsonValue] = [
        {"fact_id": "compute_unit_count", "query_result": "reported", "value": "40"},
        {"fact_id": "wave_width", "query_result": "reported", "value": "32"},
    ]
    queries.extend(
        {
            "fact_id": slot,
            "query_result": "not_exposed",
            "reason_code": "runtime_query_not_exposed",
        }
        for slot in TOPOLOGY_SLOTS[REPORTED_SLOTS:]
    )
    return queries


def route_fixture(
    spec: RouteSpec, *, with_resident_forward: bool = False
) -> tuple[JsonObject, JsonObject, JsonObject, JsonObject]:
    is_cpu = spec.device_id in {"cpu", "host_cpu"}
    scheme = "host_cpu_tuple" if is_cpu else "hip_gcn_arch_name"
    execution: JsonObject = {
        "engine_id": spec.engine_id,
        "backend_id": spec.backend_id,
        "provider_id": spec.provider_id,
        "device_id": spec.device_id,
    }
    key: JsonObject = execution | {"target_identity": {"scheme": scheme, "value": spec.device_id}}
    dtypes: list[JsonValue] = [
        {
            "dtype": dtype,
            "type_present": True,
            "library_accelerated": False,
            "native_matrix_core_on_this_device": "not_claimed",
        }
        for dtype in DTYPES
    ]
    rows_key = "predicate_observations" if spec.engine_id == "cpp_kokkos" else "provider_predicates"
    evidence: JsonObject = {
        "device_key": copy.deepcopy(key),
        "dtype_predicates": copy.deepcopy(dtypes),
        "producer_identity_sha256": PRODUCER,
        rows_key: _default_providers(spec),
        "topology_queries": _default_topology_queries(),
    }
    if spec.schema is not None:
        evidence["schema"] = spec.schema
    if with_resident_forward:
        evidence["resident_forward_sequence"] = [
            {"resolved_execution": copy.deepcopy(execution), "status": "implemented"}
        ]
    attach_assessment(evidence, spec)
    output = output_for(evidence)
    predicates = _build_predicates(spec, key, dtypes, evidence, output)
    topology = _build_topology(spec, key, evidence, output)
    report: JsonObject = {
        "capabilities": {
            "device_rows": [
                key | {"dtype_capabilities": dtypes, "instruction_routes": [], "topology": topology}
            ],
            "predicate_rows": sorted(
                predicates, key=lambda item: str(require_object(item, "row")["predicate_id"])
            ),
        }
    }
    return report, evidence, output, execution


def attach_assessment(evidence: JsonObject, spec: RouteSpec) -> None:
    if spec.battery_revision is not None:
        evidence["battery_revision"] = spec.battery_revision
        evidence["executed_runtime_identity"] = f"{spec.engine_id} synthetic"
        evidence["fixture_identity"] = {
            "source_path": "synthetic/fixture.json",
            "byte_count": "1",
            "sha256": "0" * 64,
            "schema_version": "synthetic_v1",
        }
        evidence["predicate_id"] = f"{spec.prefix}.execution_environment_strict_scalar_semantics"
        evidence["predicate_value"] = True
        evidence["witness_results"] = witness_rows_for(spec.battery_revision)
    if spec.mode == "julia_host":
        if "resident_forward_sequence" in evidence:
            evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))
        else:
            evidence["assessment_identity"] = sha256_bytes(
                canonical_json_bytes({name: evidence[name] for name in JULIA_HOST_HASH_FIELDS})
            )
    elif spec.mode == "strict_scalar":
        evidence["assessment_identity"] = "c" * 64
    elif spec.mode == "self_hash":
        evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))


def _build_predicates(
    spec: RouteSpec,
    key: JsonObject,
    dtypes: list[JsonValue],
    evidence: JsonObject,
    output: JsonObject,
) -> list[JsonValue]:
    rows_key = "predicate_observations" if spec.engine_id == "cpp_kokkos" else "provider_predicates"
    rows: list[JsonValue] = []
    for index, raw_dtype in enumerate(dtypes):
        dtype = require_object(raw_dtype, "dtype")
        for kind in DTYPE_KINDS:
            identity = f"{spec.prefix}.{dtype['dtype']}.{kind}"
            value = dtype[kind]
            row: JsonObject = key | {
                "predicate_id": identity,
                "predicate_value": value,
                "evidence_reference": None,
            }
            if value == "not_claimed":
                row["missing_proof"] = "synthetic missing native-instruction proof"
            else:
                row["evidence_reference"] = synthetic_capability_reference(
                    key, evidence, output, f"/dtype_predicates/{index}/{kind}", identity
                )
            rows.append(row)
    for index, raw_provider in enumerate(require_array(evidence[rows_key], "providers")):
        provider = require_object(raw_provider, "provider")
        identity = str(provider["predicate_id"])
        rows.append(
            key
            | {
                "predicate_id": identity,
                "predicate_value": provider["predicate_value"],
                "evidence_reference": synthetic_capability_reference(
                    key, evidence, output, f"/{rows_key}/{index}/predicate_value", identity
                ),
            }
        )
    if spec.battery_revision is not None:
        rows.append(synthetic_assessment_predicate(key, evidence, output))
    return rows


def _build_topology(
    spec: RouteSpec, key: JsonObject, evidence: JsonObject, output: JsonObject
) -> JsonObject:
    slots: dict[str, JsonObject] = {}
    for index, fact in enumerate(TOPOLOGY_SLOTS):
        if fact == "shared_memory_size":
            slots[fact] = {
                "slot_state": "not_applicable",
                "reason_code": "software_managed_shared_memory_route_not_supported",
                "route_predicate": {
                    "predicate_id": f"{spec.prefix}.software_managed_shared_memory_route_present",
                    "predicate_value": False,
                },
            }
        elif index < REPORTED_SLOTS:
            slots[fact] = {
                "slot_state": "reported",
                "value": "40" if index == 0 else "32",
                "provenance": synthetic_capability_reference(
                    key, evidence, output, f"/topology_queries/{index}/value", fact
                ),
            }
        else:
            slots[fact] = {
                "slot_state": "not_exposed",
                "reason_code": "runtime_query_not_exposed",
                "non_exposure_evidence": synthetic_capability_reference(
                    key, evidence, output, f"/topology_queries/{index}/query_result", fact
                ),
            }
    cache_hierarchy: JsonObject = {
        level: {
            field: slots[f"cache_hierarchy.{level}.{field}"] for field in ("capacity", "line_size")
        }
        for level in ("l1", "l2", "llc")
    }
    return {
        "compute_unit_count": slots["compute_unit_count"],
        "wave_width": slots["wave_width"],
        "shared_memory_size": slots["shared_memory_size"],
        "cache_hierarchy": cache_hierarchy,
    }


def rebind_evidence(
    report: JsonObject,
    evidence: JsonObject,
    *,
    assessment_mode: str = "none",
) -> JsonObject:
    if assessment_mode == "self_hash":
        evidence.pop("assessment_identity", None)
        evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))
    elif assessment_mode == "julia_host":
        evidence.pop("assessment_identity", None)
        if "resident_forward_sequence" in evidence:
            evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))
        else:
            evidence["assessment_identity"] = sha256_bytes(
                canonical_json_bytes({name: evidence[name] for name in JULIA_HOST_HASH_FIELDS})
            )
    output = output_for(evidence)
    rehash_references(report, output)
    return output
