"""Synthetic route-bound capability answers; never physical or qualification evidence."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from benchmark_support import write_stream_in_directory
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.ordinary.ordinary_requests import capability_request


def synthetic_capability_format(residency: list[JsonValue]) -> JsonObject:
    """Build the closed synthetic format control without claiming executed residency."""
    return {
        "device_rows": [],
        "dtype_denominator_id": "kamerton:engine_protocol:1.0",
        "predicate_rows": [],
        "selftest_fixture_roster_sha256": sha256_bytes(b"synthetic-fake-roster-control"),
        "training_state_residency": residency,
        "repeatability": synthetic_repeatability(
            [require_object(row, "residency")["resolved_execution"] for row in residency]
        ),
    }


def synthetic_capability_report(
    request: JsonObject,
    execution: JsonObject,
    capabilities: JsonObject,
    evidence: bytes,
    declaration: JsonObject,
) -> JsonObject:
    """Retain the synthetic capability transaction's exact report and evidence identities."""
    return {
        "contract_id": request["contract_id"],
        "request_id": request["request_id"],
        "request_sha256": sha256_bytes(canonical_json_bytes(request)),
        "verb": "capabilities",
        "status": "success",
        "exit_code": 0,
        "requested_execution": execution,
        "resolved_execution": execution,
        "inputs": [],
        "outputs": [
            {**declaration, "byte_count": str(len(evidence)), "sha256": sha256_bytes(evidence)}
        ],
        "capabilities": capabilities,
        "error": None,
        "refusal": None,
        "provenance": {
            "snapshots": [],
            "train_steps": [],
            "selftest": None,
            "update_evidence": None,
            "source_state_configuration_sha256": None,
        },
    }


def synthetic_repeatability(executions: list[JsonValue]) -> list[JsonValue]:
    """Declare only unassessed synthetic routes, never an observed repeatability claim."""
    return [
        {
            "resolved_execution": copy.deepcopy(execution),
            "declaration": "repeatable",
            "status": "not_assessed",
        }
        for execution in executions
    ]


def synthetic_capability_reference(
    key: dict[str, Any],
    evidence: dict[str, Any],
    output: dict[str, Any],
    pointer: str,
    query: str,
) -> dict[str, Any]:
    """Construct only a fixture reference to retained synthetic bytes and one question."""
    return {
        "provenance_class": "runtime_query",
        "executed_device_identity": key,
        "query_id": "SYNTHETIC." + query,
        "evidence_path": output["path"],
        "evidence_media_type": output["media_type"],
        "evidence_byte_count": output["byte_count"],
        "evidence_sha256": output["sha256"],
        "evidence_json_pointer": pointer,
        "producer_identity_sha256": evidence["producer_identity_sha256"],
        "producer_argv": ["SYNTHETIC route fixture"],
        "producer_exit_code": 0,
    }


def synthetic_route_capabilities(
    execution: dict[str, Any], evidence: dict[str, Any], output: dict[str, Any]
) -> dict[str, Any]:
    """Bind six synthetic dtype answers to this fixture route, never physical evidence."""
    key, dtypes, facts = _prepare_synthetic_evidence(execution, evidence, output)
    prefix = ".".join(str(execution[name]) for name in ("engine_id", "backend_id", "provider_id"))
    values = [
        (f"{prefix}.{dtype['dtype']}.{kind}", dtype[kind], f"/dtype_predicates/{index}/{kind}")
        for index, dtype in enumerate(dtypes)
        for kind in ("type_present", "library_accelerated", "native_matrix_core_on_this_device")
    ]
    values.extend(
        (
            row["predicate_id"],
            row["predicate_value"],
            f"/provider_predicates/{index}/predicate_value",
        )
        for index, row in enumerate(evidence.get("provider_predicates", []))
        if row["predicate_id"].startswith(prefix + ".")
    )
    if (
        isinstance(evidence.get("predicate_id"), str)
        and str(evidence["predicate_id"]).startswith(prefix + ".")
        and "predicate_value" in evidence
    ):
        values.append((evidence["predicate_id"], evidence["predicate_value"], "/predicate_value"))
    predicates = []
    for identity, value, pointer in values:
        reference = synthetic_capability_reference(key, evidence, output, pointer, identity)
        predicates.append(
            key
            | {
                "predicate_id": identity,
                "predicate_value": value,
                "evidence_reference": None if value == "not_claimed" else reference,
                **(
                    {"missing_proof": "SYNTHETIC fixture has no storage witness"}
                    if value == "not_claimed"
                    else {}
                ),
            }
        )
    slots = {
        fact: {
            "slot_state": "not_exposed",
            "reason_code": "synthetic_runtime_query_not_exposed",
            "non_exposure_evidence": synthetic_capability_reference(
                key, evidence, output, f"/topology_queries/{index}/query_result", fact
            ),
        }
        for index, fact in enumerate(facts)
    }
    topology = {fact: slots[fact] for fact in facts[:3]}
    topology["cache_hierarchy"] = {
        level: {
            kind: slots[f"cache_hierarchy.{level}.{kind}"] for kind in ("capacity", "line_size")
        }
        for level in ("l1", "l2", "llc")
    }
    return {
        "device_rows": [
            key
            | {
                "dtype_capabilities": copy.deepcopy(dtypes),
                "instruction_routes": [],
                "topology": topology,
            }
        ],
        "predicate_rows": sorted(predicates, key=lambda row: row["predicate_id"]),
    }


def _prepare_synthetic_evidence(
    execution: dict[str, Any], evidence: dict[str, Any], output: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Finalize synthetic observations and authenticate bytes before constructing their joins."""
    key = {
        name: execution[name] for name in ("engine_id", "backend_id", "provider_id", "device_id")
    }
    key["target_identity"] = evidence.get("device_key", {}).get(
        "target_identity", {"scheme": "hip_gcn_arch_name", "value": "SYNTHETIC-target"}
    )
    dtypes = copy.deepcopy(
        evidence.get(
            "dtype_predicates",
            [
                {
                    "dtype": dtype,
                    "type_present": True,
                    "library_accelerated": False,
                    "native_matrix_core_on_this_device": False,
                }
                for dtype in ("bf16", "fp32")
            ],
        )
    )
    evidence.update(device_key=key, dtype_predicates=dtypes)
    facts = [
        "compute_unit_count",
        "wave_width",
        "shared_memory_size",
        *(
            f"cache_hierarchy.{level}.{kind}"
            for level in ("l1", "l2", "llc")
            for kind in ("capacity", "line_size")
        ),
    ]
    evidence["topology_queries"] = [
        {
            "fact_id": fact,
            "query_result": "not_exposed",
            "reason_code": "synthetic_runtime_query_not_exposed",
        }
        for fact in facts
    ]
    if "assessment_identity" in evidence:
        evidence.pop("assessment_identity")
        if evidence.get("schema") == "kamerton.julia_capability_evidence/v1":
            evidence["assessment_identity"] = hashlib.sha256(
                canonical_json_bytes(
                    {
                        name: evidence[name]
                        for name in (
                            "battery_revision",
                            "device_key",
                            "executed_runtime_identity",
                            "fixture_identity",
                            "witness_results",
                        )
                    }
                )
            ).hexdigest()
        else:
            evidence["assessment_identity"] = hashlib.sha256(
                canonical_json_bytes(evidence)
            ).hexdigest()
    payload = canonical_json_bytes(evidence)
    output.update(byte_count=str(len(payload)), sha256=hashlib.sha256(payload).hexdigest())
    return key, dtypes, facts


def _rehash_evidence_references(node: JsonValue, output: JsonObject) -> None:
    if isinstance(node, list):
        for item in node:
            _rehash_evidence_references(item, output)
        return
    if not isinstance(node, dict):
        return
    if "evidence_sha256" in node:
        node["evidence_byte_count"] = output["byte_count"]
        node["evidence_sha256"] = output["sha256"]
    for value in node.values():
        _rehash_evidence_references(value, output)


def write_capability_bundle(
    root: Path,
    capabilities: JsonObject,
    evidence: JsonObject,
    execution: JsonObject,
) -> tuple[JsonObject, JsonObject]:
    """Write one schema-valid capabilities/ bundle with real stream files."""
    evidence_bytes = canonical_json_bytes(evidence)
    output: JsonObject = {
        "path": "outputs/capability.json",
        "media_type": "application/json",
        "byte_count": str(len(evidence_bytes)),
        "sha256": sha256_bytes(evidence_bytes),
    }
    _rehash_evidence_references(capabilities, output)
    binding: JsonObject = {
        "engine_id": execution["engine_id"],
        "producer_identity_sha256": evidence["producer_identity_sha256"],
    }
    request = capability_request(
        "request-" + sha256_bytes(canonical_json_bytes(binding)), execution
    )
    declaration = require_object(require_array(request["expected_outputs"], "outs")[0], "out")
    report = synthetic_capability_report(
        request, execution, capabilities, evidence_bytes, declaration
    )
    directory = root / "capabilities"
    (directory / "outputs").mkdir(parents=True)
    (directory / "request.json").write_bytes(canonical_json_bytes(request))
    (directory / "outputs/capability.json").write_bytes(evidence_bytes)
    (directory / "outputs/report.json").write_bytes(canonical_json_bytes(report))
    response: JsonObject = {
        "status": "succeeded",
        "exit_code": 0,
        "duration_ns": None,
        "timing_scope": "untimed_functional_protocol_smoke",
        "descendant_cleanup_status": "linux_subreaper_procfs_no_survivor_observed",
        "stdout": write_stream_in_directory(directory, b""),
        "stderr": write_stream_in_directory(directory, b""),
    }
    (directory / "worker-response.json").write_bytes(canonical_json_bytes(response))
    return binding, request


def synthetic_assessment_predicate(
    key: JsonObject, evidence: JsonObject, output: JsonObject
) -> JsonObject:
    """Bind a strict predicate's value to the query that produced its assessment."""
    identity = str(evidence["predicate_id"])
    reference = synthetic_capability_reference(key, evidence, output, "/predicate_value", identity)
    reference["query_id"] = evidence["assessment_identity"]
    return key | {
        "predicate_id": identity,
        "predicate_value": evidence["predicate_value"],
        "evidence_reference": reference,
    }
