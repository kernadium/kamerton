"""Large disposable TensorPacks are retained as records; comparison trained weights stay raw.

Retained benchmark evidence replaces large disposable binaries with a verified checksum/size record
(``<payload>.record.json``) rather than copying raw bytes, and keeps the regeneration recipe for
init weights and init optimizer states. The 16 MiB JSON budget (``MAXIMUM_JSON_BYTES``) is the
single threshold above which the harness refuses the ordinary file reader and streams only declared
shape-bounded TensorPack payloads (``completion_bytes``): forward weights, activation caches,
forward input/target/output tensors, and training weights and optimizer-state TensorPacks.

One explicit exception stays raw: the single ``outputs/next_parameters`` TensorPack of a
non-records-only weights-only comparison training request (``python_pytorch``), whose raw bytes are
required for independent ``TrainedWeightsProof`` layout replay. It is counted at full raw size in
``retained_bytes`` without raising the 128 MiB evidence cap, so non-records-only comparison
correctness retention fits network-1 (two 33,896,832-byte packs plus final-document reservation)
while larger models such as network-2 (302,152,064 bytes) are refused before launch by
``preflight_train_session``.

A record's content is fully determined by the transaction's request (and report, for outputs), so
verification is equality with the expected record. A record is never accepted for a payload at or
below the threshold, for comparison trained weights, while its payload still exists, or during live
consumption: the harness writes a record only after a streamed digest of the actual bytes matched
their declaration.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from ..comparison.identity import PYTORCH_ENGINE_ID
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    document_json_bytes,
    exists_at,
    parse_json_bytes,
    read_regular_descriptor,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from .completion_bytes import (
    PAYLOAD_RECORD_SUFFIX,
    forward_activation_cache_identity,
    forward_parameter_identity,
    forward_tensor_identity,
    train_optimizer_state_identity,
    train_parameter_identity,
    train_parameter_limit,
)
from .store_io import dispose_owned_files, load_owned_json, owned_parent, stream_file_record

if TYPE_CHECKING:
    from .store import FileStore

RECORD_SCHEMA = "kamerton.benchmark-payload-record/v1"
RECORD_THRESHOLD_BYTES = MAXIMUM_JSON_BYTES
# A record is a fixed field set plus the admitted model shape (well under 1 KiB in practice).
# Writer and reader both refuse a larger record, so budget checks may count each pending record
# at this size before it exists; one 4 KiB page is the stated bound, not a measured size.
MAXIMUM_RECORD_BYTES = 4096

# (field, verb, artifact name) of the only payloads the harness streams above the JSON budget.
_WEIGHTS = frozenset(
    {
        ("outputs", "init", "initial_parameters"),
        ("inputs", "forward", "parameters"),
        ("inputs", "train", "parameters"),
        ("outputs", "train", "next_parameters"),
    }
)
_OPTIMIZER_STATES = frozenset(
    {
        ("outputs", "init", "initial_optimizer_state_tensorpack"),
        ("inputs", "train", "optimizer_state_tensorpack"),
        ("outputs", "train", "next_optimizer_state_tensorpack"),
    }
)
_ACTIVATION_CACHE = ("outputs", "forward", "activation_cache")
# Forward fixtures and the forward output, bounded by their admitted shape (forward_tensor_limit).
_FORWARD_TENSORS = frozenset({("inputs", "forward", "input"), ("inputs", "forward", "target")})
_FORWARD_OUTPUT = ("outputs", "forward", "output")
_STEP_INPUT = re.compile(r"step_[0-9]{8}_input")
_RECORDABLE_NAMES = frozenset(
    {
        name
        for _field, _verb, name in (
            *_WEIGHTS,
            *_OPTIMIZER_STATES,
            _ACTIVATION_CACHE,
            *_FORWARD_TENSORS,
            _FORWARD_OUTPUT,
        )
    }
)
_FILE_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK


def record_path(payload: Path) -> Path:
    return payload.with_name(payload.name + PAYLOAD_RECORD_SUFFIX)


def is_record_path(path: Path) -> bool:
    return path.parent.name in {"inputs", "outputs"} and path.name.endswith(PAYLOAD_RECORD_SUFFIX)


def _weights_only_train_declaration(request: JsonObject) -> JsonObject | None:
    """Return the sole ``next_parameters`` output of a weights-only comparison train request."""
    if request.get("verb") != "train":
        return None
    execution = request.get("requested_execution")
    if not isinstance(execution, dict) or execution.get("engine_id") != PYTORCH_ENGINE_ID:
        return None
    outputs = request.get("expected_outputs")
    if not isinstance(outputs, list) or len(outputs) != 1 or not isinstance(outputs[0], dict):
        return None
    declaration = require_object(outputs[0], "trained weights declaration")
    if declaration.get("name") != "next_parameters":
        return None
    return declaration


def _requires_raw_trained_weights(request: JsonObject, field: str, reference: JsonObject) -> bool:
    return (
        field == "outputs"
        and reference.get("name") == "next_parameters"
        and _weights_only_train_declaration(request) is not None
    )


def retained_trained_weights_limit(path: Path) -> int | None:
    """Exact model extent when ``path`` is a kept raw comparison trained-weights output.

    Fits network-1 correctness bundles under the 128 MiB evidence cap; larger comparison models
    are refused before launch by ``preflight_train_session``.
    """
    if path.parent.name != "outputs" or path.name != "next_parameters":
        return None
    directory = path.parent.parent
    request_path = directory / "request.json"
    if request_path.is_symlink() or not request_path.is_file():
        return None
    request = load_owned_json(directory, request_path, "trained weights request")
    declaration = _weights_only_train_declaration(request)
    if declaration is None:
        return None
    return train_parameter_limit(request, declaration)


def retained_bytes(path: Path) -> int:
    """Bytes a file will occupy in published evidence: a large payload becomes its record.

    Only a file at a disposable recordable location is discounted; weights-only comparison outputs
    keep their raw bytes for the trained-weights layout proof and therefore count in full.
    """
    size = path.stat(follow_symlinks=False).st_size
    if size > RECORD_THRESHOLD_BYTES and is_recordable_location(path):
        if retained_trained_weights_limit(path) is not None:
            return size
        return MAXIMUM_RECORD_BYTES
    return size


def is_recordable_location(path: Path) -> bool:
    """A transaction input/output named like a payload that may be retained as its record."""
    return path.parent.name in {"inputs", "outputs"} and (
        path.name in _RECORDABLE_NAMES or _STEP_INPUT.fullmatch(path.name) is not None
    )


def _parameter_identity(request: JsonObject, reference: JsonObject) -> tuple[int, str]:
    configuration = require_object(request.get("configuration"), "parameter configuration")
    if request.get("verb") == "train" or (
        request.get("verb") == "init" and configuration.get("optimizer_configuration") is not None
    ):
        return train_parameter_identity(request, reference)
    return forward_parameter_identity(request, reference)


def payload_identity(request: JsonObject, field: str, reference: JsonObject) -> tuple[int, str]:
    """Declared identity of a recordable payload; refuse every other artifact or a small one."""
    if _requires_raw_trained_weights(request, field, reference):
        raise BenchmarkError(
            "BENCH_PAYLOAD_RECORD",
            "comparison trained weights must be retained as bytes, not a record",
        )
    name = str(reference.get("name"))
    key = (field, request.get("verb"), "input" if _STEP_INPUT.fullmatch(name) else name)
    if key in _WEIGHTS:
        identity = _parameter_identity(request, reference)
    elif key in _OPTIMIZER_STATES:
        identity = train_optimizer_state_identity(request, reference)
    elif key == _ACTIVATION_CACHE:
        identity = forward_activation_cache_identity(request, reference)
    elif key in _FORWARD_TENSORS or key == _FORWARD_OUTPUT:
        identity = forward_tensor_identity(request, reference)
    else:
        raise BenchmarkError(
            "BENCH_PAYLOAD_RECORD",
            "only declared weights, optimizer states, caches and shape-bounded tensors "
            "have records",
        )
    if identity[0] <= RECORD_THRESHOLD_BYTES:
        raise BenchmarkError(
            "BENCH_PAYLOAD_RECORD", "a payload within the JSON budget is retained as its bytes"
        )
    return identity


def expected_record(request: JsonObject, field: str, reference: JsonObject) -> JsonObject:
    """The one record a declared large payload may leave in retained evidence."""
    byte_count, sha256 = payload_identity(request, field, reference)
    return {
        "schema": RECORD_SCHEMA,
        "name": reference["name"],
        "path": reference["path"],
        "byte_count": byte_count,
        "sha256": sha256,
        "request_sha256": sha256_bytes(canonical_json_bytes(request)),
        "regeneration": _regeneration(request, str(reference["name"])),
    }


def _regeneration(request: JsonObject, name: str) -> JsonValue:
    """Init weights are generated exactly from the model shape and the seed of their request.

    Init optimizer states are determined by the model shape and optimizer configuration. Forward
    and training copies bind to their init output via replay prefix verification, while updated
    training states, activation caches, outputs, and repository fixtures carry no init recipe.
    """
    if request.get("verb") != "init":
        return None
    configuration = require_object(request["configuration"], "init configuration")
    if name == "initial_optimizer_state_tensorpack":
        return {
            "model_configuration": configuration["model_configuration"],
            "optimizer_configuration": configuration["optimizer_configuration"],
        }
    seeds = [
        require_object(value, "init input")
        for value in require_array(request["inputs"], "init inputs")
        if require_object(value, "init input").get("name") == "initialization_input"
    ]
    if len(seeds) != 1:
        raise BenchmarkError("BENCH_PAYLOAD_RECORD", "init weights lack their one seed input")
    return {
        "model_configuration": configuration["model_configuration"],
        "initialization_input": {name: seeds[0][name] for name in ("byte_count", "sha256")},
    }


def verify_payload_record(
    serialized: bytes, request: JsonObject, field: str, reference: JsonObject
) -> tuple[int, str]:
    """Authenticate retained record bytes against the declaration they replace."""
    if len(serialized) > MAXIMUM_RECORD_BYTES:
        raise BenchmarkError("BENCH_PAYLOAD_RECORD", "payload record exceeds its stated bound")
    expected = expected_record(request, field, reference)
    if parse_json_bytes(serialized, "payload record") != expected or serialized != (
        canonical_json_bytes(expected)
    ):
        raise BenchmarkError("BENCH_PAYLOAD_RECORD", "payload record differs from its declaration")
    return int(str(expected["byte_count"])), str(expected["sha256"])


def recorded_identity(root: Path, record: Path) -> JsonObject:
    """Validate one retained record file and return the identity of the payload it replaces."""
    if not is_record_path(record):
        raise BenchmarkError("BENCH_PAYLOAD_RECORD", "payload record is outside inputs/outputs")
    field = record.parent.name
    name = record.name.removesuffix(PAYLOAD_RECORD_SUFFIX)
    directory = record.parent.parent
    # Anchored at the transaction directory, not ``root``, which may be a FileStore fd alias.
    request = load_owned_json(directory, directory / "request.json", "recorded payload request")
    document = (
        request
        if field == "inputs"
        else load_owned_json(
            directory, directory / "outputs/report.json", "recorded payload report"
        )
    )
    references = [
        require_object(value, "declared payload")
        for value in require_array(document[field], "declared payloads")
        if require_object(value, "declared payload").get("name") == name
    ]
    if len(references) != 1 or references[0].get("path") != f"{field}/{name}":
        raise BenchmarkError("BENCH_PAYLOAD_RECORD", "payload record has no single declaration")
    with owned_parent(directory, record) as (parent, leaf):
        if exists_at(parent, name):
            raise BenchmarkError("BENCH_PAYLOAD_RECORD", "payload and its record both retained")
        try:
            descriptor = os.open(leaf, _FILE_FLAGS, dir_fd=parent)
        except OSError as error:
            raise BenchmarkError("BENCH_FILE_READ", "cannot read payload record") from error
        try:
            serialized = read_regular_descriptor(descriptor)
        finally:
            os.close(descriptor)
    byte_count, sha256 = verify_payload_record(serialized, request, field, references[0])
    payload = directory / f"{field}/{name}"
    return {
        "path": payload.relative_to(root).as_posix(),
        "byte_count": byte_count,
        "sha256": sha256,
    }


def recorded_identities(root: Path, directory: Path) -> list[JsonValue]:
    """Payload identities of every validated record retained under one transaction directory."""
    return [
        recorded_identity(root, path)
        for path in sorted(directory.rglob("*" + PAYLOAD_RECORD_SUFFIX))
        if is_record_path(path)
    ]


def retain_payload_records(store: FileStore, directory: Path) -> None:
    """Replace each declared payload above the threshold by its record after a streamed digest.

    The caller has finished every read of these bytes. Small payloads stay as bytes; a large file
    that is not a declared weight or activation cache is refused, never silently kept or dropped.
    """
    # Anchor nofollow walks at the transaction directory: a FileStore root is a /proc/self/fd
    # alias that cannot itself be opened nofollow (as in copy_forward_parameters).
    request = load_owned_json(directory, directory / "request.json", "payload request")
    retained_raw: set[Path] = set()
    for field, reference in _declared_payloads(directory, request):
        payload = directory / validate_relative_path(
            require_string(reference["path"], "payload path"), "payload path"
        )
        try:
            size = payload.stat(follow_symlinks=False).st_size
        except FileNotFoundError:
            continue
        if size <= RECORD_THRESHOLD_BYTES:
            continue
        if _requires_raw_trained_weights(request, field, reference):
            expected = train_parameter_identity(request, reference)
            observed = stream_file_record(directory, payload)
            if (observed["byte_count"], observed["sha256"]) != expected:
                raise BenchmarkError(
                    "BENCH_TRAIN_ARTIFACT", "large payload differs from its declaration"
                )
            retained_raw.add(payload)
            continue
        expected = payload_identity(request, field, reference)
        observed = stream_file_record(directory, payload)
        if (observed["byte_count"], observed["sha256"]) != expected:
            raise BenchmarkError(
                "BENCH_TRAIN_ARTIFACT", "large payload differs from its declaration"
            )
        record = document_json_bytes(
            expected_record(request, field, reference), description="payload record"
        )
        if len(record) > MAXIMUM_RECORD_BYTES:
            raise BenchmarkError("BENCH_PAYLOAD_RECORD", "payload record exceeds its stated bound")
        store.create_once_bytes(record_path(payload), record)
        dispose_owned_files(directory, {}, [payload])
    if any(
        path not in retained_raw
        and path.stat(follow_symlinks=False).st_size > RECORD_THRESHOLD_BYTES
        for path in directory.rglob("*")
        if path.is_file() and not path.is_symlink()
    ):
        raise BenchmarkError("BENCH_PAYLOAD_RECORD", "an undeclared large file would be retained")


def _declared_payloads(directory: Path, request: JsonObject) -> list[tuple[str, JsonObject]]:
    """Every request input, plus every reported output once the engine has reported."""
    declared = [
        ("inputs", require_object(value, "input"))
        for value in require_array(request["inputs"], "inputs")
    ]
    report = directory / "outputs/report.json"
    if report.exists():
        outputs = load_owned_json(directory, report, "payload report")["outputs"]
        declared += [
            ("outputs", require_object(value, "output"))
            for value in require_array(outputs, "outputs")
        ]
    return declared
