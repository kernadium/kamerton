"""Exact H1 TensorPack/CAS transport shared by the witness and its Torch-free parent collector."""

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from kamerton_canonical.runner.artifacts.content_store import (
    ContentAddressedBundle,
    ContentObjectIdentity,
    object_path_for_sha256,
)
from kamerton_canonical.runner.protocol.request_records import decode_canonical_selection_json
from kamerton_canonical.runner.suite.generation_source import generation_source_record
from kamerton_canonical.tensorpack import (
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_identity import stored_array_identity

_MANIFEST_FIELDS = frozenset(
    {
        "evidence_kind",
        "claim_boundary",
        "profile",
        "profile_store_boundaries",
        "runtime",
        "implementation",
        "case_count",
        "graph_state_count",
        "cases",
        "shared_input_scope",
    }
)
_CASE_FIELDS = frozenset(
    {
        "suite_identity",
        "case_manifest_identity",
        "roster_id",
        "case_id",
        "variant_id",
        "numeric_mode",
        "declared_phase_ids",
        "declared_comparison_sites",
        "comparison_scope",
        "configuration",
        "batch_identity",
        "input",
        "target",
        "initial_parameters",
        "initial_state",
        "input_authorities",
        "graph_only",
        "steps",
        "reset",
    }
)
_STATE_FIELDS = frozenset(
    {
        "identity",
        "configuration_identity",
        "initialization_identity",
        "update_count",
        "records",
        "decoded_logical_moments",
    }
)
_GRAPH_ONLY_FIELDS = frozenset({"forward", "backward"})
_STEP_FIELDS = frozenset(
    {
        "training_input_identity",
        "optimizer_input_identity",
        "before_state_identity",
        "frozen_cohorts",
        "graph_leg",
        "forward",
        "backward",
        "state",
    }
)
_RESET_FIELDS = frozenset(
    {
        "material_identity",
        "material_source_kind",
        "authority_identity",
        "initialization_identity",
        "seed_identity",
        "prng_semantics_id",
        "action_identity",
        "expected_material_identity",
        "slices",
        "before_state_identity",
        "input_identity",
        "event_identity",
        "selected_cohorts",
        "state",
    }
)
_SLICE_FIELDS = frozenset({"block_number", "intermediate_index", "generation", "records"})
_RECORD_FIELDS = frozenset({"name", "dtype", "shape", "byte_count", "payload_sha256", "tensorpack"})
_STORED_RECORD_FIELDS = _RECORD_FIELDS | {"record_identity"}
_AUTHORITY_FIELDS = frozenset({"role", "path", "sha256", "retained_input", "scope"})
FOUR_APPLY_PHASE_COUNT = 4


def training_lifecycle_requires_reset(phase_count: int, *, message: str) -> bool:
    """Validate that a training phase count is 1 or 4 and return whether a reset is required."""
    if phase_count not in (1, FOUR_APPLY_PHASE_COUNT):
        raise ValueError(message)
    return phase_count == FOUR_APPLY_PHASE_COUNT


def tensor_reference(bundle: ContentAddressedBundle, record: TensorRecord) -> dict[str, object]:
    """Carry the original witness inventory and put exact payload bytes in a one-record pack."""
    return {
        "name": record.name,
        "dtype": record.dtype.name.lower(),
        "shape": list(record.shape),
        "byte_count": str(len(record.payload)),
        "payload_sha256": hashlib.sha256(record.payload).hexdigest(),
        "tensorpack": asdict(bundle.add_object(encode_tensorpack((record,)))),
    }


def _collection_reference(value: object) -> ContentObjectIdentity:
    """Parse a CAS reference, not an arbitrary external file locator."""
    if type(value) is not dict or set(value) != {"path", "byte_count", "sha256"}:
        raise ValueError("collected calibration reference fields differ")
    row = cast(dict[str, object], value)
    path, count, digest = row["path"], row["byte_count"], row["sha256"]
    if (
        type(path) is not str
        or type(count) is not int
        or count <= 0
        or type(digest) is not str
        or path != object_path_for_sha256(digest)
    ):
        raise ValueError("collected calibration reference identity differs")
    return ContentObjectIdentity(path, count, digest)


def collected_payload(root: Path, reference: ContentObjectIdentity) -> bytes:
    """Authenticate original collection bytes before any semantic interpretation."""
    reference = _collection_reference(asdict(reference))
    path = root / reference.path
    if (
        root.resolve(strict=True) != root
        or any(value.is_symlink() for value in (root, path, *path.parents[:3]))
        or not path.is_file()
    ):
        raise ValueError("collected calibration object is not a contained regular file")
    payload = path.read_bytes()
    if (
        len(payload) != reference.byte_count
        or hashlib.sha256(payload).hexdigest() != reference.sha256
    ):
        raise ValueError("collected calibration object identity differs")
    return payload


def _require_object(
    value: object, expected_fields: frozenset[str], message: str
) -> dict[str, object]:
    if type(value) is not dict or set(value) != expected_fields:
        raise ValueError(message)
    return cast(dict[str, object], value)


def _require_list(value: object, message: str) -> list[object]:
    if type(value) is not list:
        raise ValueError(message)
    return value


def decode_h1_manifest(workspace_root: Path, raw: bytes) -> dict[str, Any]:
    """Verify the child emitted a closed manifest from the current clean implementation."""
    decoded = decode_canonical_selection_json(raw)
    document = _require_object(decoded, _MANIFEST_FIELDS, "collected H1 manifest fields differ")
    if document["evidence_kind"] != "first_independent_declared_stored_graph_lifecycle":
        raise ValueError("collected H1 evidence kind differs")
    implementation = document["implementation"]
    current = generation_source_record(workspace_root)
    if (
        current["source_dirty"]
        or type(implementation) is not dict
        or {name: implementation.get(name) for name in current} != current
    ):
        raise ValueError("collected H1 must identify the current clean producer source")
    return cast(dict[str, Any], document)


def _record_metadata_matches(row: dict[str, object], record: TensorRecord) -> bool:
    shape = row["shape"]
    if (
        type(shape) is not list
        or any(type(dimension) is not int for dimension in shape)
        or shape != list(record.shape)
    ):
        return False
    return (
        row["name"] == record.name
        and row["dtype"] == record.dtype.name.lower()
        and row["byte_count"] == str(len(record.payload))
        and row["payload_sha256"] == hashlib.sha256(record.payload).hexdigest()
    )


def _decode_tensorpack_record(
    row: dict[str, object], read: Callable[[ContentObjectIdentity], bytes]
) -> TensorRecord:
    reference = _collection_reference(row["tensorpack"])
    raw = read(reference)
    records = decode_tensorpack(
        raw,
        expected_sha256=reference.sha256,
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=reference.byte_count,
            maximum_total_payload_byte_count=reference.byte_count,
            maximum_tensor_count=1,
        ),
    )
    if len(records) != 1:
        raise ValueError("collected H1 tensorpack must contain exactly one record")
    record = records[0]
    if not _record_metadata_matches(row, record):
        raise ValueError("collected H1 stored record identity differs")
    return record


def _decode_graph_record(
    value: object, read: Callable[[ContentObjectIdentity], bytes]
) -> TensorRecord:
    row = _require_object(value, _RECORD_FIELDS, "collected H1 graph record fields differ")
    return _decode_tensorpack_record(row, read)


def _decode_stored_record(
    value: object, read: Callable[[ContentObjectIdentity], bytes]
) -> TensorRecord:
    row = _require_object(value, _STORED_RECORD_FIELDS, "collected H1 stored record fields differ")
    record = _decode_tensorpack_record(row, read)
    if row["record_identity"] != stored_array_identity(
        record.name, record.dtype.name.lower(), record.shape, record.payload
    ):
        raise ValueError("collected H1 framed record identity differs")
    return record


def _decode_authority(value: object, read: Callable[[ContentObjectIdentity], bytes]) -> bytes:
    row = _require_object(value, _AUTHORITY_FIELDS, "collected H1 input authority fields differ")
    reference = row["retained_input"]
    if row["role"] == "reset_slice_carrier_identity_only":
        if reference is not None:
            raise ValueError("collected H1 carrier identity must not retain undisclosed bytes")
        return b""
    identity = _collection_reference(reference)
    if identity.sha256 != row["sha256"]:
        raise ValueError("collected H1 input authority identity differs")
    return read(identity)


def _verify_stored_records(
    value: object, read: Callable[[ContentObjectIdentity], bytes], message: str
) -> None:
    for item in _require_list(value, message):
        _decode_stored_record(item, read)


def _verify_graph_records(
    value: object, read: Callable[[ContentObjectIdentity], bytes], message: str
) -> None:
    for item in _require_list(value, message):
        _decode_graph_record(item, read)


def _verify_state(value: object, read: Callable[[ContentObjectIdentity], bytes]) -> None:
    state = _require_object(value, _STATE_FIELDS, "collected H1 state fields differ")
    _verify_stored_records(state["records"], read, "collected H1 state records differ")
    _verify_stored_records(
        state["decoded_logical_moments"], read, "collected H1 state moments differ"
    )


def _verify_reset(value: object, read: Callable[[ContentObjectIdentity], bytes]) -> None:
    reset = _require_object(value, _RESET_FIELDS, "collected H1 reset fields differ")
    for item in _require_list(reset["slices"], "collected H1 reset slices differ"):
        slice_row = _require_object(item, _SLICE_FIELDS, "collected H1 reset slice fields differ")
        _verify_stored_records(
            slice_row["records"], read, "collected H1 reset slice records differ"
        )
    _verify_state(reset["state"], read)


def _verify_training_lifecycle(
    case: dict[str, object],
    steps: list[object],
    phase_count: int,
    read: Callable[[ContentObjectIdentity], bytes],
) -> None:
    if case["initial_state"] is None:
        raise ValueError("collected H1 training case lacks initial state")
    _verify_state(case["initial_state"], read)
    requires_reset = training_lifecycle_requires_reset(
        phase_count, message="collected H1 training case step count differs"
    )
    if len(steps) != phase_count:
        raise ValueError("collected H1 training case step count differs")
    for item in steps:
        step = _require_object(item, _STEP_FIELDS, "collected H1 step fields differ")
        _verify_graph_records(step["forward"], read, "collected H1 step forward records differ")
        _verify_graph_records(step["backward"], read, "collected H1 step backward records differ")
        _verify_state(step["state"], read)
    if (case["reset"] is not None) != requires_reset:
        raise ValueError("collected H1 reset presence differs from declared phases")
    if case["reset"] is not None:
        _verify_reset(case["reset"], read)


def _verify_case(value: object, read: Callable[[ContentObjectIdentity], bytes]) -> int:
    case = _require_object(value, _CASE_FIELDS, "collected H1 case fields differ")
    phases = _require_list(case["declared_phase_ids"], "collected H1 declared phases differ")
    if not phases or any(type(item) is not str for item in phases):
        raise ValueError("collected H1 declared phases differ")
    _decode_stored_record(case["input"], read)
    _decode_stored_record(case["target"], read)
    _verify_stored_records(
        case["initial_parameters"], read, "collected H1 initial parameters differ"
    )
    for item in _require_list(case["input_authorities"], "collected H1 input authorities differ"):
        _decode_authority(item, read)
    steps = _require_list(case["steps"], "collected H1 steps differ")
    if case["graph_only"] is not None:
        if (
            len(phases) != 1
            or case["initial_state"] is not None
            or steps
            or case["reset"] is not None
        ):
            raise ValueError("collected H1 graph-only case shape differs")
        graph = _require_object(
            case["graph_only"], _GRAPH_ONLY_FIELDS, "collected H1 graph fields differ"
        )
        _verify_graph_records(graph["forward"], read, "collected H1 graph forward records differ")
        _verify_graph_records(graph["backward"], read, "collected H1 graph backward records differ")
    else:
        _verify_training_lifecycle(case, steps, len(phases), read)
    return len(phases)


def verify_h1_document(
    document: Mapping[str, Any], read: Callable[[ContentObjectIdentity], bytes]
) -> None:
    """Verify closed H1 schema, phase/step/reset counts, graph_state_count, and CAS objects."""
    manifest = _require_object(document, _MANIFEST_FIELDS, "collected H1 manifest fields differ")
    total_phases = sum(
        _verify_case(case, read)
        for case in _require_list(manifest["cases"], "collected H1 cases differ")
    )
    if manifest["graph_state_count"] != str(total_phases):
        raise ValueError("collected H1 graph state count differs")
