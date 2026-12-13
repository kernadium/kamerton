"""Rooted final-byte capture and post-clock identity proofs; consumption never hashes."""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ..adaptive.adaptive_parameters import MAXIMUM_EVIDENCE_BYTES
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    descriptor_identity,
    exists_at,
    open_parent_at,
    parse_json_bytes,
    read_regular_descriptor,
    require_array,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from .training_extents import (
    admitted_shape_configuration,
    declared_tensorpack,
    fp32_parameter_extent,
    identity_within,
    train_optimizer_state_identity,
    train_optimizer_state_limit,
    train_parameter_identity,
    train_parameter_limit,
)

# Inspection-only CLI commands must not require the optional canonical/numerical package.
# A forward shape budget, unlike inspection, cannot substitute another shape implementation.
try:
    from kamerton_canonical.configuration import plan_parameter_shapes
    from kamerton_canonical.tensorpack import TensorDType, tensorpack_extent
except ModuleNotFoundError as missing_dependency:
    if missing_dependency.name not in {"numpy", "kamerton_canonical"}:
        raise

# Ordinary JSON and small outputs retain their 16 MiB limit. Only declared parameters,
# optimizer state TensorPacks, forward activation caches and forward input/target/output tensors
# use their model-derived extent and are hashed by streaming; records-only state drains retain
# their transient-state policy. Above the same 16 MiB budget retained evidence keeps a payload
# record, never the bytes (payload_records.py), so the 128 MiB retained-evidence total bounds
# what a bundle keeps; exact shape extents bound their transient reads.
PAYLOAD_RECORD_SUFFIX = ".record.json"
_STEP_INPUT = re.compile(r"step_[0-9]{8}_input")
_MAXIMUM_FINAL_OUTPUTS = 5
_MINIMUM_OUTPUT_PATH_PARTS = 2
_FILE_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW


def forward_parameter_limit(request: JsonObject, reference: JsonObject) -> int | None:
    """Use the admitted model's exact FP32-master TensorPack extent, never a filename budget."""
    verb = request.get("verb")
    role = "initial_parameters" if verb == "init" else "parameters" if verb == "forward" else None
    if role is None or reference.get("name") != role:
        return None
    declarations = request.get("expected_outputs" if verb == "init" else "inputs")
    if not isinstance(declarations, list):
        return None
    if verb == "init" and [require_object(row, "output").get("name") for row in declarations] != [
        "initial_parameters",
        "initialization_record",
    ]:
        return None
    declared = [
        require_object(row, "artifact")
        for row in declarations
        if isinstance(row, dict) and row.get("name") == role
    ]
    if len(declared) != 1 or any(
        reference.get(key) != declared[0].get(key)
        for key in ("name", "path", "contract_id", "media_type")
    ):
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "forward parameters differ from their declaration"
        )
    if (
        reference.get("contract_id") != "kamerton:tensorpack:1.0"
        or reference.get("media_type") != "application/vnd.kamerton.tensorpack.v1"
    ):
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "forward parameters are not declared TensorPack"
        )
    configuration = require_object(request.get("configuration"), "forward configuration")
    if configuration.get("optimizer_configuration", "absent") is not None:
        return None
    return _forward_parameter_extent(configuration)


def forward_activation_cache_limit(request: JsonObject, reference: JsonObject) -> int | None:
    """Bound a declared forward activation cache by its admitted model and batch, never by name."""
    if request.get("verb") != "forward" or reference.get("name") != "activation_cache":
        return None
    if not declared_tensorpack(
        request.get("expected_outputs"), reference, "forward activation cache"
    ):
        return None
    configuration = require_object(request.get("configuration"), "forward configuration")
    if configuration.get("optimizer_configuration", "absent") is not None:
        return None
    return _forward_activation_cache_extent(configuration)


def forward_activation_cache_identity(
    request: JsonObject, reference: JsonObject
) -> tuple[int, str]:
    """Check a reported cache identity within its model bound before any binary read."""
    limit = forward_activation_cache_limit(request, reference)
    if limit is None:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "forward activation cache is not admitted")
    return identity_within(reference, limit, "activation cache")


def forward_tensor_extent(configuration: JsonObject, role: str) -> int:
    """Exact one-record TensorPack extent of a forward input, target or output (TENSORPACK-001).

    Every engine reads one record: input FP32 [batch, input_width]; target FP32
    [batch, output_width] for mean squared error or UINT32 [batch] for softmax cross entropy;
    output at FP32, the wider admitted output store. A prediction-only configuration bounds its
    post-clock target by the wider FP32 layout. A forward tensor keeps its 128 MiB per-tensor
    ceiling; above the 16 MiB JSON budget retained evidence keeps its record, not its bytes.
    """
    admitted = admitted_shape_configuration(configuration)
    workload, model = admitted.workload_configuration, admitted.model_configuration
    if workload is None:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "forward tensor has no declared batch")
    batch = workload.batch_size
    layouts = {
        "input": (TensorDType.FP32, (batch, model.input_width)),
        "target": (TensorDType.UINT32, (batch,))
        if workload.loss_identity == "softmax_cross_entropy"
        else (TensorDType.FP32, (batch, model.output_width)),
        "output": (TensorDType.FP32, (batch, model.output_width)),
    }
    dtype, shape = layouts[role]
    extent, _tensors, _payload = tensorpack_extent(((role, dtype.byte_count, shape),))
    if extent > MAXIMUM_EVIDENCE_BYTES:
        raise BenchmarkError(
            "BENCH_ARTIFACT_BUDGET", f"forward {role} exceeds 128 MiB retained evidence"
        )
    return extent


def forward_tensor_limit(request: JsonObject, reference: JsonObject) -> int | None:
    """Bound a declared forward input, step input, target or output by its admitted shape."""
    name = reference.get("name")
    role = "input" if _STEP_INPUT.fullmatch(str(name)) else name
    if request.get("verb") != "forward" or role not in {"input", "target", "output"}:
        return None
    field = "expected_outputs" if role == "output" else "inputs"
    if not declared_tensorpack(request.get(field), reference, f"forward {role}"):
        return None
    configuration = require_object(request.get("configuration"), "forward configuration")
    if configuration.get("optimizer_configuration", "absent") is not None:
        return None
    return forward_tensor_extent(configuration, str(role))


def forward_tensor_identity(request: JsonObject, reference: JsonObject) -> tuple[int, str]:
    """Check a declared forward tensor identity within its shape bound before any binary read."""
    limit = forward_tensor_limit(request, reference)
    if limit is None:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "forward tensor shape is not admitted")
    return identity_within(reference, limit, "forward tensor")


def _forward_activation_cache_extent(configuration: JsonObject) -> int:
    """Upper-bound a producer-private activation_cache_v1 from the admitted model and batch.

    PROTOCOL-001 leaves the cache inventory to its producer (the C++ Kokkos cache, for example,
    also keeps storage-dtype copies of the weights), so no exact layout exists. The bound admits
    one FP32 copy of every canonical parameter plus, for each parameter's operation and each
    batch row, its input row, its output row and one statistic, all at FP64, the widest
    TensorPack float. Record names here only account for header bytes. A cache above the JSON
    budget is retained as its record, so no retained-evidence ceiling applies to this read.
    """
    admitted = admitted_shape_configuration(configuration)
    if admitted.workload_configuration is None:
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "forward activation cache has no declared batch"
        )
    batch_size = admitted.workload_configuration.batch_size
    layout: list[tuple[str, int, tuple[int, ...]]] = []
    for descriptor in plan_parameter_shapes(admitted.model_configuration):
        shape = descriptor.shape.dimensions
        name = descriptor.name.canonical_name
        # derived: one input row (shape[-1]), one output row (shape[0]) and one statistic.
        activation_shape = (batch_size, shape[0] + shape[-1] + 1)
        layout.append((f"parameters.{name}", TensorDType.FP32.byte_count, shape))
        layout.append((f"activations.{name}", TensorDType.FP64.byte_count, activation_shape))
    extent, _tensors, _payload = tensorpack_extent(layout)
    return extent


def _forward_parameter_extent(configuration: JsonObject) -> int:
    """The exact FP32-master TensorPack extent of the admitted model's canonical shape plan.

    Masters above the JSON budget are retained as their record, never their bytes, so the
    128 MiB retained-evidence ceiling does not bound this transient read; the exact extent does.
    """
    admitted = admitted_shape_configuration(configuration)
    return fp32_parameter_extent(admitted.model_configuration)[0]


def forward_parameter_identity(request: JsonObject, reference: JsonObject) -> tuple[int, str]:
    """Check the declared identity within its shape bound before any binary copy or read."""
    limit = forward_parameter_limit(request, reference)
    if limit is None:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "forward parameter shape is not admitted")
    spelling = require_string(reference.get("byte_count"), "parameter byte count")
    if not spelling.isascii() or not spelling.isdecimal() or not 0 < int(spelling) <= limit:
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "forward parameters exceed their exact shape extent"
        )
    return int(spelling), require_sha256(
        reference.get("sha256"), "parameter digest", error_code="BENCH_TRAIN_ARTIFACT"
    )


@dataclass(frozen=True, slots=True)
class CapturedFile:
    path: str
    payload: bytes
    metadata: tuple[int, ...]
    parent_fd: int
    leaf: str
    streamed_descriptor: int | None = None

    def record(self) -> JsonObject:
        """Fingerprint stable consumed state only after the existing clock has stopped."""
        verify_captured_identity(self)
        if self.streamed_descriptor is None:
            count, digest = len(self.payload), sha256_bytes(self.payload)
        else:
            count, digest = descriptor_identity(self.streamed_descriptor)
        verify_captured_identity(self)
        return {"path": self.path, "byte_count": count, "sha256": digest}


@dataclass(frozen=True, slots=True)
class CompletedBytes:
    root_fd: int
    request: CapturedFile
    files: tuple[CapturedFile, ...]
    stream_states: bool = False
    # None during live consumption. Replay maps each declared output whose large payload is not
    # retained to its record bytes, and also admits input records.
    recorded: dict[str, bytes] | None = None

    def records(self) -> list[JsonObject]:
        """Hash the captured bytes only after the worker has stopped its clock."""
        return [file.record() for file in self.files]

    def close(self) -> None:
        for file in self.files:
            if file.streamed_descriptor is not None:
                os.close(file.streamed_descriptor)


@dataclass(frozen=True, slots=True)
class CompletionReadPlan:
    root_fd: int
    request: CapturedFile
    output_locations: tuple[tuple[str, int, str], ...]
    streamed_paths: frozenset[str] = frozenset()
    streamed_limits: dict[str, int] = field(default_factory=dict)
    stream_states: bool = False
    recorded: dict[str, bytes] | None = None

    def consume(self) -> CompletedBytes:
        """Read only admitted final outputs and report; never re-read inputs."""
        files: list[CapturedFile] = []
        try:
            for path, parent, leaf in self.output_locations:
                if self.recorded is not None and path in self.recorded:
                    continue
                files.append(
                    read_streamed_file(
                        path, parent, leaf, maximum_bytes=self.streamed_limits.get(path)
                    )
                    if path in self.streamed_paths
                    else read_captured_file(path, parent, leaf)
                )
            return CompletedBytes(
                self.root_fd, self.request, tuple(files), self.stream_states, self.recorded
            )
        except BaseException:
            CompletedBytes(self.root_fd, self.request, tuple(files)).close()
            raise

    def close(self) -> None:
        for _path, parent, _leaf in self.output_locations:
            os.close(parent)


def _model_extent(request: JsonObject, declaration: JsonObject) -> int | None:
    """Model-derived extent of a declared parameter, optimizer-state, cache, or tensor output."""
    for limit in (
        forward_parameter_limit,
        forward_activation_cache_limit,
        forward_tensor_limit,
        train_parameter_limit,
        train_optimizer_state_limit,
    ):
        extent = limit(request, declaration)
        if extent is not None:
            return extent
    return None


def prepare_completion(
    root_fd: int, *, stream_states: bool = False, accept_records: bool = False
) -> CompletionReadPlan:
    """Admit bounded request-owned output locations before the timed invocation.

    Only replay accepts records: a live completion reads every declared output's bytes.
    """
    request = read_captured_file("request.json", root_fd, "request.json")
    document = parse_json_bytes(request.payload, "ordinary request")
    declarations = require_array(document.get("expected_outputs"), "declared final outputs")
    if not 1 <= len(declarations) <= _MAXIMUM_FINAL_OUTPUTS:
        raise BenchmarkError("BENCH_TRAIN_COMPLETION", "declared final output count exceeds bound")
    paths = [
        validate_relative_path(
            require_string(require_object(value, "output declaration").get("path"), "output path"),
            "declared final output",
        )
        for value in declarations
    ]
    paths.append("outputs/report.json")
    if len(paths) != len(set(paths)) or any(
        len(PurePosixPath(path).parts) < _MINIMUM_OUTPUT_PATH_PARTS
        or PurePosixPath(path).parts[0] != "outputs"
        for path in paths
    ):
        raise BenchmarkError("BENCH_PATH", "final output locations escape or duplicate outputs")
    locations: list[tuple[str, int, str]] = []
    try:
        for path in paths:
            parent, leaf = open_parent_at(root_fd, PurePosixPath(path).parts, create=False)
            locations.append((path, parent, leaf))
        streamed = frozenset(
            str(require_object(value, "output")["path"])
            for value in declarations
            if stream_states
            and require_object(value, "output").get("media_type")
            == "application/vnd.kamerton.tensorpack.v1"
        )
        limits: dict[str, int] = {}
        if not stream_states:
            for value in declarations:
                declaration = require_object(value, "output declaration")
                if (
                    declaration.get("contract_id") != "kamerton:tensorpack:1.0"
                    or declaration.get("media_type") != "application/vnd.kamerton.tensorpack.v1"
                ):
                    continue
                limit = _model_extent(document, declaration)
                if limit is not None and limit > MAXIMUM_JSON_BYTES:
                    limits[str(declaration["path"])] = limit
        recorded = (
            {
                path: record
                for path, parent, leaf in locations
                if path != "outputs/report.json"
                and (record := read_payload_record_at(parent, leaf)) is not None
            }
            if accept_records
            else None
        )
        return CompletionReadPlan(
            root_fd,
            request,
            tuple(locations),
            streamed | frozenset(limits),
            limits,
            stream_states,
            recorded,
        )
    except BaseException:
        for _path, parent, _leaf in locations:
            os.close(parent)
        raise


def read_payload_record_at(parent_fd: int, leaf: str) -> bytes | None:
    """Return the retained record bytes of an absent payload; None while the payload exists.

    The caller still authenticates the record against its declaration; this only reads it.
    """
    if exists_at(parent_fd, leaf) or not exists_at(parent_fd, leaf + PAYLOAD_RECORD_SUFFIX):
        return None
    try:
        descriptor = os.open(leaf + PAYLOAD_RECORD_SUFFIX, _FILE_FLAGS, dir_fd=parent_fd)
    except OSError as caught_error:
        raise BenchmarkError("BENCH_FILE_READ", "cannot open payload record") from caught_error
    try:
        return read_regular_descriptor(descriptor, description=leaf + PAYLOAD_RECORD_SUFFIX)
    finally:
        os.close(descriptor)


def read_captured_file(path: str, parent_fd: int, leaf: str) -> CapturedFile:
    try:
        descriptor = os.open(leaf, _FILE_FLAGS, dir_fd=parent_fd)
    except OSError as caught_error:
        raise BenchmarkError("BENCH_FILE_READ", "cannot open admitted artifact") from caught_error
    try:
        before = file_metadata(descriptor)
        # Read the retained inode, not a second lookup of a replaceable path.
        payload = read_regular_descriptor(descriptor, description=path)
        after = file_metadata(descriptor)
        try:
            live = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
        except OSError as caught_error:
            raise BenchmarkError(
                "BENCH_TRAIN_ARTIFACT", "consumed file disappeared"
            ) from caught_error
        if before != after or before != metadata_identity(live) or len(payload) != before[2]:
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "final file changed while consumed")
        return CapturedFile(path, payload, before, parent_fd, leaf)
    finally:
        os.close(descriptor)


def verify_captured_identity(file: CapturedFile) -> None:
    """Reject an inode replacement or write after consumption, outside the clock."""
    try:
        descriptor = os.open(file.leaf, _FILE_FLAGS, dir_fd=file.parent_fd)
    except OSError as caught_error:
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "consumed file disappeared or became unsafe"
        ) from caught_error
    try:
        if file_metadata(descriptor) != file.metadata:
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "consumed file identity changed")
        if (
            file.streamed_descriptor is not None
            and file_metadata(file.streamed_descriptor) != file.metadata
        ):
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "consumed state descriptor changed")
    finally:
        os.close(descriptor)


def read_streamed_file(
    path: str, parent_fd: int, leaf: str, *, maximum_bytes: int | None = None
) -> CapturedFile:
    """Redirect the existing final-byte drain to a bounded buffer, retaining the owned fd."""
    try:
        descriptor = os.open(leaf, _FILE_FLAGS, dir_fd=parent_fd)
    except OSError as caught_error:
        raise BenchmarkError("BENCH_FILE_READ", "cannot open admitted state") from caught_error
    try:
        before = file_metadata(descriptor)
        if maximum_bytes is not None and before[2] > maximum_bytes:
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "state exceeds its admitted shape extent")
        count = 0
        # Same once-per-run completion drain; no hashing or per-step work is added here.
        while chunk := os.read(descriptor, 1 << 20):
            count += len(chunk)
            if maximum_bytes is not None and count > maximum_bytes:
                raise BenchmarkError(
                    "BENCH_TRAIN_ARTIFACT", "state grew beyond its admitted shape extent"
                )
        after = file_metadata(descriptor)
        live = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
        if before != after or before != metadata_identity(live) or count != before[2]:
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "streamed state length changed")
        return CapturedFile(path, b"", before, parent_fd, leaf, descriptor)
    except OSError as caught_error:
        os.close(descriptor)
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "cannot consume admitted state"
        ) from caught_error
    except BaseException:
        os.close(descriptor)
        raise


def file_metadata(descriptor: int) -> tuple[int, ...]:
    metadata = os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise BenchmarkError("BENCH_FILE_READ", "artifact is not a singly-linked regular file")
    return metadata_identity(metadata)


def metadata_identity(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
        metadata.st_mode,
        metadata.st_nlink,
    )


def open_completion_directory(directory: Path) -> int:
    return os.open(directory, _DIRECTORY_FLAGS)


__all__ = [
    "PAYLOAD_RECORD_SUFFIX",
    "CapturedFile",
    "CompletedBytes",
    "CompletionReadPlan",
    "admitted_shape_configuration",
    "file_metadata",
    "forward_activation_cache_identity",
    "forward_activation_cache_limit",
    "forward_parameter_identity",
    "forward_parameter_limit",
    "forward_tensor_extent",
    "forward_tensor_identity",
    "forward_tensor_limit",
    "fp32_parameter_extent",
    "metadata_identity",
    "open_completion_directory",
    "prepare_completion",
    "read_captured_file",
    "read_payload_record_at",
    "read_streamed_file",
    "train_optimizer_state_identity",
    "train_optimizer_state_limit",
    "train_parameter_identity",
    "train_parameter_limit",
    "verify_captured_identity",
]
