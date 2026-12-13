"""Generate the independently specified fake dotnet_educational capability-query executable."""

from __future__ import annotations

import hashlib
import sys

from kamerton_benchmark.jsonio import JsonObject, JsonValue, canonical_json_bytes, require_object

_ROUTE = "dotnet_educational.cpu_scalar.project_owned_scalar"
_STRICT = _ROUTE + ".execution_environment_strict_scalar_semantics"
_SHARED = _ROUTE + ".software_managed_shared_memory_route_present"
_VECTOR = _ROUTE + ".vector_instruction_route_present"
_PREDICATE_POINTERS = {
    _STRICT: "/predicate_value",
    _SHARED: "/provider_predicates/0/predicate_value",
    _VECTOR: "/provider_predicates/1/predicate_value",
    **{
        f"{_ROUTE}.{dtype}.{field}": f"/dtype_predicates/{index}/{field}"
        for index, dtype in enumerate(("bf16", "fp32"))
        for field in ("type_present", "library_accelerated", "native_matrix_core_on_this_device")
    },
}
_TOPOLOGY_FACTS = (
    "compute_unit_count",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
)
_PRODUCER_ARGV: list[JsonValue] = [
    "kamerton-engine-dotnet_educational",
    "capabilities",
    "--request",
    "request.json",
    "--report",
    "outputs/report.json",
]
_DEVICE: JsonObject = {
    "backend_id": "cpu_scalar",
    "device_id": "host_cpu",
    "engine_id": "dotnet_educational",
    "provider_id": "project_owned_scalar",
    "target_identity": {"scheme": "dotnet_rid", "value": "fake-cpu"},
}


def fake_engine_source() -> str:
    """Render an executable whose complete capability denominator is cross-bound."""
    capabilities, evidence = fake_capability_fixture()
    return render_fake_engine(capabilities, evidence)


def fake_capability_fixture() -> tuple[JsonObject, JsonObject]:
    """Expose synthetic educational evidence for closed adapter fixture reuse, not authority."""
    producer = hashlib.sha256(b"fake-assembly\n").hexdigest()
    evidence = _evidence(producer)
    evidence_bytes = canonical_json_bytes(evidence)
    output: JsonObject = {
        "byte_count": str(len(evidence_bytes)),
        "contract_id": "kamerton:engine_protocol:1.0",
        "media_type": "application/json",
        "name": "capability_evidence",
        "path": "outputs/capability.json",
        "sha256": hashlib.sha256(evidence_bytes).hexdigest(),
    }
    capabilities = _capabilities(evidence, output, producer)
    return capabilities, evidence


def render_fake_engine(capabilities: JsonObject, evidence: JsonObject) -> str:
    """Render supplied synthetic artifacts using the existing fake process controls."""
    return _FAKE_ENGINE_TEMPLATE.format(
        capabilities=repr(canonical_json_bytes(capabilities)),
        evidence=repr(canonical_json_bytes(evidence)),
        python=sys.executable,
    )


def _evidence(producer: str) -> JsonObject:
    dtypes: list[JsonValue] = [
        {
            "dtype": dtype,
            "library_accelerated": False,
            "native_matrix_core_on_this_device": False,
            "type_present": True,
        }
        for dtype in ("bf16", "fp32")
    ]
    providers: list[JsonValue] = [
        {"predicate_id": _SHARED, "predicate_value": False},
        {"predicate_id": _VECTOR, "predicate_value": False},
    ]
    return {
        "assessment_identity": "0" * 64,
        "battery_revision": "fake_battery_v1",
        "device_key": _DEVICE,
        "dtype_predicates": dtypes,
        "executed_runtime_identity": "fake-runtime",
        "fixture_identity": {
            "byte_count": "1",
            "schema_version": "fake_fixture_v1",
            "sha256": "0" * 64,
            "source_path": "fake/fixture.json",
        },
        "predicate_id": _STRICT,
        "predicate_value": True,
        "producer_identity_sha256": producer,
        "provider_predicates": providers,
        "schema": "kamerton.dotnet_capability_evidence/v1",
        "topology_queries": [
            {
                "fact_id": fact,
                "query_result": "not_exposed",
                "reason_code": "runtime_query_not_exposed",
            }
            for fact in _TOPOLOGY_FACTS
        ],
        "witness_results": [],
    }


def _capabilities(evidence: JsonObject, output: JsonObject, producer: str) -> JsonObject:
    predicate_rows: list[JsonValue] = []
    for predicate_id, pointer in sorted(_PREDICATE_POINTERS.items()):
        value = _pointer_value(evidence, pointer)
        reference = _reference(output, producer, pointer)
        if pointer.startswith("/provider_predicates/"):
            reference.update(
                capability_predicate={
                    "predicate_id": predicate_id,
                    "predicate_value": value,
                },
                provenance_class="compile_target",
                target_identity=_DEVICE["target_identity"],
            )
        else:
            query_id = (
                evidence["assessment_identity"]
                if pointer == "/predicate_value"
                else ("dotnet_educational.runtime_query." + predicate_id)
            )
            reference.update(
                executed_device_identity=_DEVICE,
                provenance_class="runtime_query",
                query_id=query_id,
            )
        predicate_rows.append(
            {
                **_DEVICE,
                "evidence_reference": reference,
                "predicate_id": predicate_id,
                "predicate_value": value,
            }
        )
    device = {
        **_DEVICE,
        "dtype_capabilities": evidence["dtype_predicates"],
        "instruction_routes": [],
        "topology": _topology(output, producer),
    }
    return {
        "device_rows": [device],
        "dtype_denominator_id": "kamerton:engine_protocol:1.0",
        "predicate_rows": predicate_rows,
        "selftest_fixture_roster_sha256": hashlib.sha256(
            b"synthetic-fake-roster-control"
        ).hexdigest(),
        "training_state_residency": _residency_rows(),
        "repeatability": [
            {
                "resolved_execution": require_object(row, "residency row")["resolved_execution"],
                "declaration": "repeatable",
                "status": "not_assessed",
            }
            for row in _residency_rows()
        ],
    }


def _residency_rows() -> list[JsonValue]:
    """Two synthetic format-control routes, never actual shipped selftest evidence."""

    routes: list[JsonObject] = [
        {
            "accumulation_dtype": "fp32",
            "backend_id": "cpu_scalar",
            "compute_dtype": dtype,
            "configuration_id": f"dotnet_educational_cpu_scalar_{dtype}",
            "device_id": "host_cpu",
            "engine_id": "dotnet_educational",
            "master_dtype": "fp32",
            "materialization_permission": "forbid",
            "provider_id": "project_owned_scalar",
            "storage_dtype": dtype,
            "target_id": "cpu",
        }
        for dtype in ("bf16", "fp32")
    ]
    routes.sort(key=lambda route: hashlib.sha256(canonical_json_bytes(route)).hexdigest())
    return [{"resolved_execution": route, "status": "implemented"} for route in routes]


def _topology(output: JsonObject, producer: str) -> JsonObject:
    slots: list[JsonValue] = [
        _not_exposed(output, producer, index, fact) for index, fact in enumerate(_TOPOLOGY_FACTS)
    ]
    caches: JsonObject = {
        level: {"capacity": slots[index], "line_size": slots[index + 1]}
        for level, index in (("l1", 1), ("l2", 3), ("llc", 5))
    }
    return {
        "cache_hierarchy": caches,
        "compute_unit_count": slots[0],
        "shared_memory_size": {
            "reason_code": "software_managed_shared_memory_route_not_supported",
            "route_predicate": {"predicate_id": _SHARED, "predicate_value": False},
            "slot_state": "not_applicable",
        },
        "wave_width": {
            "reason_code": "vector_instruction_route_not_supported",
            "route_predicate": {"predicate_id": _VECTOR, "predicate_value": False},
            "slot_state": "not_applicable",
        },
    }


def _not_exposed(output: JsonObject, producer: str, index: int, fact_id: str) -> JsonObject:
    pointer = f"/topology_queries/{index}/query_result"
    reference = _reference(output, producer, pointer)
    reference.update(
        executed_device_identity=_DEVICE,
        provenance_class="runtime_query",
        query_id="dotnet_educational.runtime_query.topology." + fact_id,
    )
    return {
        "non_exposure_evidence": reference,
        "reason_code": "runtime_query_not_exposed",
        "slot_state": "not_exposed",
    }


def _reference(output: JsonObject, producer: str, pointer: str) -> JsonObject:
    return {
        "evidence_byte_count": output["byte_count"],
        "evidence_json_pointer": pointer,
        "evidence_media_type": output["media_type"],
        "evidence_path": output["path"],
        "evidence_sha256": output["sha256"],
        "producer_argv": _PRODUCER_ARGV,
        "producer_exit_code": 0,
        "producer_identity_sha256": producer,
    }


def _pointer_value(evidence: JsonObject, pointer: str) -> bool:
    current: JsonValue = evidence
    for segment in pointer[1:].split("/"):
        if isinstance(current, list):
            current = current[int(segment)]
        else:
            assert isinstance(current, dict)
            current = current[segment]
    assert isinstance(current, bool)
    return current


_FAKE_ENGINE_TEMPLATE = """#!{python}
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()

request_path = Path(sys.argv[sys.argv.index("--request") + 1])
report_path = Path(sys.argv[sys.argv.index("--report") + 1])
request_bytes = request_path.read_bytes()
request = json.loads(request_bytes)
cell = "cell-two" if "cell-two" in str(Path.cwd()) else "cell-one"
with Path(os.environ["FAKE_BENCH_LOG"]).open("a", encoding="utf-8") as log:
    log.write(cell + "|" + request["request_id"] + "\\n")
if cell == "cell-two" and os.environ.get("FAKE_BENCH_BLOCK") == "1":
    sentinel = Path(os.environ["FAKE_BENCH_SENTINEL"])
    released = sentinel.with_suffix(".released")
    if not released.exists():
        descendant_mode = os.environ.get("FAKE_BENCH_DESCENDANT_MODE")
        if descendant_mode:
            pid_path = Path(os.environ["FAKE_BENCH_DESCENDANT_PID"])
            if os.fork() == 0:
                if descendant_mode != "same-group":
                    os.setsid()
                if descendant_mode == "double-fork" and os.fork() != 0:
                    os._exit(0)
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                pid_path.write_text(str(os.getpid()), encoding="utf-8")
                time.sleep(60)
                os._exit(0)
            while not pid_path.exists():
                time.sleep(0.01)
        sentinel.write_text("blocked", encoding="utf-8")
        deadline = time.monotonic() + 60
        while sentinel.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        released.write_text("released", encoding="utf-8")
    if os.environ.get("FAKE_BENCH_FAIL_AFTER_BLOCK") == "1":
        raise RuntimeError("forced failure after stale owner was released")
evidence_path = Path("outputs/capability.json")
evidence = {evidence}
evidence_path.write_bytes(evidence)
output = {{
    "byte_count": str(len(evidence)),
    "contract_id": "kamerton:engine_protocol:1.0",
    "media_type": "application/json",
    "name": "capability_evidence",
    "path": "outputs/capability.json",
    "sha256": hashlib.sha256(evidence).hexdigest(),
}}
report = {{
    "capabilities": json.loads({capabilities}),
    "contract_id": request["contract_id"],
    "error": None,
    "exit_code": 0,
    "inputs": [],
    "outputs": [output],
    "provenance": {{
        "snapshots": [],
        "train_steps": [],
        "selftest": None,
        "update_evidence": None,
        "source_state_configuration_sha256": None,
    }},
    "refusal": None,
    "request_id": request["request_id"],
    "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
    "requested_execution": request["requested_execution"],
    "resolved_execution": request["requested_execution"],
    "status": "success",
    "verb": "capabilities",
}}
report_path.write_bytes(encode(report))
"""


__all__ = ["fake_engine_source"]
