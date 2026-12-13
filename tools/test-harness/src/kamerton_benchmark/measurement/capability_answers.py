"""Non-.NET route capability answer, evidence-format, witness-roster and predicate checks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..comparison.identity import PYTORCH_ENGINE_ID, pytorch_device_identity
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_exact_fields,
    require_object,
    require_sha256,
    require_string,
    resolve_json_pointer,
    sha256_bytes,
)
from .capability_contracts import (
    CAPABILITY_DTYPES,
    DTYPE_PREDICATE_KINDS,
    ROUTE_CONTRACTS,
    STRICT_SCALAR_ROSTERS,
)
from .capability_topology import (
    is_array_index,
    pointer_segments,
    strict_json_equal,
    verify_evidence_reference,
    verify_route_topology,
)

_DEVICE_KEY_FIELDS = ("engine_id", "backend_id", "provider_id", "device_id", "target_identity")
_EXECUTION_KEY_FIELDS = ("engine_id", "backend_id", "provider_id", "device_id")
_PREDICATE_ARRAY_KEYS = ("provider_predicates", "predicates", "queries", "predicate_observations")
_JULIA_HOST_HASH_FIELDS = (
    "battery_revision",
    "device_key",
    "executed_runtime_identity",
    "fixture_identity",
    "witness_results",
)
_HEX64 = re.compile(r"^[0-9a-f]{16}\Z", flags=re.ASCII)
_TWO_POINTER_PARTS = 2
_THREE_POINTER_PARTS = 3


@dataclass(frozen=True, slots=True)
class _RouteContext:
    evidence: JsonObject
    output: JsonObject
    device_key: JsonObject
    prefix: str
    extra_predicate_ids: frozenset[str] = frozenset()


def verify_route_capability_answers(
    report: JsonObject, evidence: JsonObject, output: JsonObject, execution: JsonObject
) -> None:
    """Verify device key, all predicates, instruction routes, topology and evidence format."""
    capabilities = require_object(report["capabilities"], "capabilities")
    devices = require_array(capabilities["device_rows"], "devices")
    if len(devices) != 1:
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "capability device denominator differs")
    device = require_object(devices[0], "device")
    key = _verify_device_key(device, evidence, execution)
    dtypes = [
        require_object(value, "dtype")
        for value in require_array(device["dtype_capabilities"], "dtypes")
    ]
    if [row["dtype"] for row in dtypes] != list(CAPABILITY_DTYPES):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "required dtype answers differ")
    prefix = ".".join(str(execution[name]) for name in ("engine_id", "backend_id", "provider_id"))
    contract = ROUTE_CONTRACTS.get((str(execution["engine_id"]), str(execution["backend_id"])))
    extra_ids = contract.extra_predicate_ids if contract is not None else frozenset()
    context = _RouteContext(evidence, output, key, prefix, extra_ids)
    predicate_by_id = _verify_predicates(capabilities, dtypes, context)
    _verify_instruction_routes(device, dtypes)
    verify_route_topology(device, evidence, output, key, predicate_by_id)
    _verify_evidence_format(evidence, execution, prefix)


def _verify_device_key(
    device: JsonObject, evidence: JsonObject, execution: JsonObject
) -> JsonObject:
    key: JsonObject = {name: device[name] for name in _DEVICE_KEY_FIELDS}
    target = require_object(key["target_identity"], "capability target identity")
    require_exact_fields(target, frozenset({"scheme", "value"}), "capability target identity")
    if (
        not require_string(target["scheme"], "target scheme").strip()
        or not require_string(target["value"], "target value").strip()
    ):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "capability target identity is blank")
    if any(not strict_json_equal(key[name], execution[name]) for name in _EXECUTION_KEY_FIELDS):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "capability answers belong to another route")
    evidence_key = require_object(evidence.get("device_key"), "capability evidence device")
    if not strict_json_equal(evidence_key, key):
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "capability evidence device differs from route"
        )
    if execution["engine_id"] == PYTORCH_ENGINE_ID or target["scheme"] == "torch_cpu_capability":
        native_device, scheme, api = pytorch_device_identity(execution)
        observed = require_object(evidence.get("observations"), "PyTorch device observations")
        if (
            target["scheme"] != scheme
            or observed.get("runtime_device") != native_device
            or observed.get("runtime_api") != api
            or observed.get("runtime_target_value") != target["value"]
            or observed.get("target_identity") != target
        ):
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY", "PyTorch target differs from its native observation"
            )
    return key


def _verify_capability_producer(evidence: JsonObject, execution: JsonObject) -> None:
    producer_digest = require_sha256(
        evidence.get("producer_identity_sha256"),
        "capability producer identity",
        error_code="BENCH_ROUTE_CAPABILITY",
    )
    if execution["engine_id"] == PYTORCH_ENGINE_ID:
        producer = evidence.get("producer")
        if (
            not isinstance(producer, dict)
            or sha256_bytes(canonical_json_bytes(producer)) != producer_digest
        ):
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY",
                "capability producer record differs from its bound identity",
            )


def _verify_evidence_format(evidence: JsonObject, execution: JsonObject, prefix: str) -> None:
    _verify_capability_producer(evidence, execution)
    route = (str(execution["engine_id"]), str(execution["backend_id"]))
    contract = ROUTE_CONTRACTS.get(route)
    if contract is None:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY",
            f"capability evidence contract is unregistered for route {route[0]}:{route[1]}",
        )
    if contract.schema is None:
        if "schema" in evidence:
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY", "unexpected schema field in capability evidence"
            )
    elif evidence.get("schema") != contract.schema:
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "capability evidence schema differs")
    if contract.assessment == "self_hash":
        _verify_self_hash(evidence)
    elif contract.assessment == "julia_host":
        _verify_julia_host_assessment(evidence)
    elif contract.assessment == "strict_scalar" or "assessment_identity" in evidence:
        _require_assessment_sha256(evidence)
    if contract.battery_revision is not None:
        _verify_strict_scalar_evidence(evidence, contract.battery_revision, prefix)


def _require_assessment_sha256(evidence: JsonObject) -> str:
    raw_identity = evidence.get("assessment_identity")
    if not isinstance(raw_identity, str):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "capability assessment identity is missing")
    return require_sha256(
        raw_identity,
        "capability assessment identity",
        error_code="BENCH_ROUTE_CAPABILITY",
    )


def _verify_self_hash(evidence: JsonObject) -> None:
    expected = sha256_bytes(
        canonical_json_bytes(
            {name: value for name, value in evidence.items() if name != "assessment_identity"}
        )
    )
    if _require_assessment_sha256(evidence) != expected:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "capability assessment identity does not bind evidence"
        )


def _verify_julia_host_assessment(evidence: JsonObject) -> None:
    if "resident_forward_sequence" in evidence:
        _verify_self_hash(evidence)
        return
    if any(name not in evidence for name in _JULIA_HOST_HASH_FIELDS):
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "host capability evidence lacks assessment binding fields"
        )
    expected = sha256_bytes(
        canonical_json_bytes({name: evidence[name] for name in _JULIA_HOST_HASH_FIELDS})
    )
    if _require_assessment_sha256(evidence) != expected:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "host capability assessment identity does not bind evidence"
        )


def _verify_strict_scalar_evidence(
    evidence: JsonObject, expected_revision: str, prefix: str
) -> None:
    revision = require_string(evidence.get("battery_revision"), "battery revision")
    if revision != expected_revision or expected_revision not in STRICT_SCALAR_ROSTERS:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "strict scalar battery revision differs from route contract"
        )
    if not require_string(
        evidence.get("executed_runtime_identity"), "executed runtime identity"
    ).strip():
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "strict scalar capability evidence is incomplete"
        )
    expected_predicate_id = f"{prefix}.execution_environment_strict_scalar_semantics"
    if (
        require_string(evidence.get("predicate_id"), "strict scalar predicate id")
        != expected_predicate_id
    ):
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "strict scalar predicate id differs from route contract"
        )
    require_object(evidence.get("fixture_identity"), "strict scalar fixture identity")
    witnesses = [
        require_object(value, "strict scalar witness")
        for value in require_array(evidence.get("witness_results"), "strict scalar witnesses")
    ]
    required_roster = STRICT_SCALAR_ROSTERS[expected_revision]
    witness_ids = [
        require_string(row.get("witness_id"), "strict scalar witness id") for row in witnesses
    ]
    if len(witness_ids) != len(required_roster) or set(witness_ids) != required_roster:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY",
            "strict scalar witness roster differs from declared battery revision",
        )
    recomputed_all_passed = True
    for row in witnesses:
        passed = row.get("passed")
        expected_bits = require_string(row.get("expected_bits"), "witness expected bits")
        observed_bits = require_string(row.get("observed_bits"), "witness observed bits")
        if (
            not isinstance(passed, bool)
            or _HEX64.fullmatch(expected_bits) is None
            or _HEX64.fullmatch(observed_bits) is None
        ):
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY", "strict scalar witness entry is malformed"
            )
        recomputed = expected_bits == observed_bits
        if passed is not recomputed:
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY",
                "strict scalar witness verdict differs from observed bits",
            )
        recomputed_all_passed = recomputed_all_passed and recomputed
    value = evidence.get("predicate_value")
    if not isinstance(value, bool) or value is not recomputed_all_passed:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "strict scalar verdict differs from witness results"
        )


def _is_route_predicate_id(identity: str, context: _RouteContext) -> bool:
    return identity.startswith(context.prefix + ".") or identity in context.extra_predicate_ids


def _verify_predicates(
    capabilities: JsonObject, dtypes: list[JsonObject], context: _RouteContext
) -> dict[str, JsonValue]:
    predicates = [
        require_object(value, "predicate")
        for value in require_array(capabilities["predicate_rows"], "predicates")
    ]
    dtype_ids = {
        f"{context.prefix}.{dtype['dtype']}.{kind}": dtype[kind]
        for dtype in dtypes
        for kind in DTYPE_PREDICATE_KINDS
    }
    by_id: dict[str, JsonValue] = {}
    for row in predicates:
        identity = require_string(row.get("predicate_id"), "predicate id")
        if (
            identity in by_id
            or not _is_route_predicate_id(identity, context)
            or any(
                not strict_json_equal(row.get(name), context.device_key[name])
                for name in _DEVICE_KEY_FIELDS
            )
        ):
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "dtype/predicate answers do not join")
        answer = row["predicate_value"]
        if identity not in dtype_ids and answer == "not_claimed":
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "provider predicate cannot be unclaimed")
        by_id[identity] = answer
    for identity, expected_value in dtype_ids.items():
        if identity not in by_id or not strict_json_equal(by_id[identity], expected_value):
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "dtype/predicate answers do not join")
    for row in predicates:
        _verify_route_answer_proof(row, context.evidence, context.output, context.device_key)
    for identity, evidence_value in _evidence_route_predicates(context).items():
        if identity not in by_id or not strict_json_equal(by_id[identity], evidence_value):
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY", "retained evidence predicate missing or differs in report"
            )
    return by_id


def _record_evidence_predicate(
    found: dict[str, JsonValue], context: _RouteContext, identity: str, value: JsonValue
) -> None:
    if not _is_route_predicate_id(identity, context):
        return
    if identity in found and not strict_json_equal(found[identity], value):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "conflicting evidence predicate rows")
    found[identity] = value


def _record_dtype_evidence_rows(
    found: dict[str, JsonValue],
    context: _RouteContext,
    rows_key: str,
    kinds: tuple[str, ...],
) -> None:
    if rows_key not in context.evidence:
        return
    seen_dtypes: set[str] = set()
    for value in require_array(context.evidence[rows_key], f"evidence {rows_key}"):
        row = require_object(value, f"evidence {rows_key} row")
        dtype = require_string(row.get("dtype"), f"evidence {rows_key} dtype")
        if dtype in seen_dtypes:
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", f"duplicate {rows_key} dtype row")
        seen_dtypes.add(dtype)
        for kind in kinds:
            if kind in row:
                _record_evidence_predicate(
                    found, context, f"{context.prefix}.{dtype}.{kind}", row[kind]
                )


def _record_top_level_evidence_predicate(
    found: dict[str, JsonValue], context: _RouteContext
) -> None:
    evidence = context.evidence
    if "predicate_id" not in evidence:
        return
    top_id = require_string(evidence["predicate_id"], "top-level evidence predicate id")
    if not top_id.strip():
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "top-level evidence predicate id is blank")
    if not _is_route_predicate_id(top_id, context):
        return
    if "predicate_value" not in evidence:
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "top-level evidence predicate lacks value")
    found[top_id] = evidence["predicate_value"]


def _evidence_route_predicates(context: _RouteContext) -> dict[str, JsonValue]:
    evidence = context.evidence
    found: dict[str, JsonValue] = {}
    _record_top_level_evidence_predicate(found, context)
    for rows_key in _PREDICATE_ARRAY_KEYS:
        if rows_key not in evidence:
            continue
        for value in require_array(evidence[rows_key], f"evidence {rows_key}"):
            row = require_object(value, f"evidence {rows_key} row")
            identity = require_string(row.get("predicate_id"), "evidence predicate id")
            if "predicate_value" not in row:
                raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "malformed evidence predicate row")
            _record_evidence_predicate(found, context, identity, row["predicate_value"])
    if "predicate_values" in evidence:
        values = require_object(evidence["predicate_values"], "evidence predicate_values")
        for identity, answer in values.items():
            _record_evidence_predicate(found, context, identity, answer)
    _record_dtype_evidence_rows(found, context, "dtype_predicates", DTYPE_PREDICATE_KINDS)
    _record_dtype_evidence_rows(found, context, "matmul_probes", ("library_accelerated",))
    return found


def _verify_instruction_routes(device: JsonObject, dtypes: list[JsonObject]) -> None:
    for value in require_array(device["instruction_routes"], "instruction routes"):
        route = require_object(value, "instruction route")
        if route["claimed"] is True and route["mechanism_kind"] == "matrix":
            selected = [row for row in dtypes if row["dtype"] == route["dtype"]]
            if len(selected) != 1 or selected[0]["native_matrix_core_on_this_device"] is not True:
                raise BenchmarkError(
                    "BENCH_ROUTE_CAPABILITY",
                    "unknown or negative answer cannot claim matrix instructions",
                )


def _verify_route_answer_proof(
    row: JsonObject, evidence: JsonObject, output: JsonObject, key: JsonObject
) -> None:
    answer = row["predicate_value"]
    identity = require_string(row["predicate_id"], "predicate id")
    if answer == "not_claimed":
        proof = require_string(row.get("missing_proof"), "missing proof")
        if row.get("evidence_reference") is not None or not proof.strip():
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY", "unknown answer must name missing proof without evidence"
            )
        if _retained_unknown_answer(evidence, identity) != answer:
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY", "unknown answer differs from retained evidence"
            )
        return
    if not isinstance(answer, bool) or "missing_proof" in row:
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "proven answer must be boolean")
    reference = require_object(row["evidence_reference"], "answer evidence")
    pointer = verify_evidence_reference(
        reference, evidence, output, key, predicate=(identity, answer)
    )
    prefix = ".".join(str(key[name]) for name in ("engine_id", "backend_id", "provider_id"))
    if resolve_json_pointer(evidence, pointer) is not answer or not _pointer_matches_predicate(
        evidence, pointer, identity, prefix
    ):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "proven answer evidence does not join")


def _pointer_matches_predicate(
    evidence: JsonObject, pointer: str, identity: str, prefix: str
) -> bool:
    segments = pointer_segments(pointer)
    if segments == ["predicate_value"]:
        return evidence.get("predicate_id") == identity
    if len(segments) == _TWO_POINTER_PARTS and segments[0] == "predicate_values":
        return isinstance(evidence.get("predicate_values"), dict) and segments[1] == identity
    if (
        len(segments) == _THREE_POINTER_PARTS
        and segments[0] in _PREDICATE_ARRAY_KEYS
        and segments[2] == "predicate_value"
        and isinstance(evidence.get(segments[0]), list)
        and is_array_index(segments[1])
    ):
        parent = resolve_json_pointer(evidence, f"/{segments[0]}/{segments[1]}")
        return isinstance(parent, dict) and parent.get("predicate_id") == identity
    if (
        len(segments) == _THREE_POINTER_PARTS
        and segments[0] in {"dtype_predicates", "matmul_probes"}
        and isinstance(evidence.get(segments[0]), list)
        and is_array_index(segments[1])
    ):
        parts = identity.rsplit(".", 2)
        allowed_kinds = (
            ("library_accelerated",) if segments[0] == "matmul_probes" else DTYPE_PREDICATE_KINDS
        )
        parent = resolve_json_pointer(evidence, f"/{segments[0]}/{segments[1]}")
        return (
            len(parts) == _THREE_POINTER_PARTS
            and parts[0] == prefix
            and parts[1] in CAPABILITY_DTYPES
            and parts[2] in allowed_kinds
            and segments[2] == parts[2]
            and isinstance(parent, dict)
            and parent.get("dtype") == parts[1]
        )
    return False


def _retained_unknown_answer(evidence: JsonObject, identity: str) -> JsonValue:
    """Read existing producer representations without minting proof for an unknown answer."""
    if "predicates" in evidence or "queries" in evidence:
        rows_key = "queries" if "queries" in evidence else "predicates"
        if any(
            name in evidence
            for name in {"predicates", "queries", "predicate_values", "dtype_predicates"}
            - {rows_key}
        ):
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "mixed predicate representations")
        answers: dict[str, JsonValue] = {}
        for value in require_array(evidence[rows_key], "evidence predicates"):
            row = require_object(value, "evidence predicate")
            selected = require_string(row.get("predicate_id"), "evidence predicate id")
            if selected in answers or "predicate_value" not in row:
                raise BenchmarkError(
                    "BENCH_ROUTE_CAPABILITY", "duplicate or malformed evidence predicate"
                )
            answers[selected] = row["predicate_value"]
        return answers.get(identity)
    if "predicate_values" in evidence:
        return require_object(evidence["predicate_values"], "evidence predicate_values").get(
            identity
        )
    dtype, kind = identity.rsplit(".", 2)[1:]
    candidates = [
        require_object(value, "evidence dtype")
        for value in require_array(evidence.get("dtype_predicates"), "evidence dtypes")
        if require_object(value, "evidence dtype")["dtype"] == dtype
    ]
    return candidates[0].get(kind) if len(candidates) == 1 else None


__all__ = ["_verify_route_answer_proof", "verify_route_capability_answers"]
