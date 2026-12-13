"""Immutable GRAPH-001 activation-cache records and one-use lifecycle checks."""

import hashlib
import hmac
import re
import threading
from dataclasses import dataclass, replace
from typing import final

import numpy as np

from ..configuration import ModelConfiguration, WorkloadConfiguration
from ..configuration.workload import _revalidate_workload_configuration
from ..data_type import Float64Tensor, FloatTensor, NumericMode, require_numeric_mode
from ..errors import CanonicalReferenceError
from ..kernels.graph_elementary import RmsCache
from ..kernels.tolerance_arithmetic import ToleranceProfile
from .registry import block_prefix

_BATCH_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z", flags=re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


@final
class _ActivationCacheAuthority:
    """Own the process-local one-use right to consume one forward invocation cache."""

    __slots__ = ("_consumed", "_lock", "_parameter_fingerprint_sha256", "_tolerance_profile")

    def __init__(
        self,
        parameter_fingerprint_sha256: str,
        *,
        tolerance_profile: ToleranceProfile | None = None,
    ) -> None:
        self._consumed = False
        self._lock = threading.Lock()
        self._parameter_fingerprint_sha256 = parameter_fingerprint_sha256
        self._tolerance_profile = tolerance_profile

    @property
    def tolerance_profile(self) -> ToleranceProfile | None:
        """Carry the private recipe belonging to this exact one-use forward cache."""
        return self._tolerance_profile

    def authenticate_parameter_fingerprint(self, actual: str) -> None:
        if actual != self._parameter_fingerprint_sha256:
            raise CanonicalReferenceError(
                "forward cache was produced from different parameter bytes"
            )

    def consume(self) -> None:
        with self._lock:
            if self._consumed:
                raise CanonicalReferenceError(
                    "forward cache lifecycle authority was already consumed"
                )
            self._consumed = True


@final
@dataclass(frozen=True, slots=True)
class BlockActivationRecord:
    """Record the GRAPH-001 forward intermediates retained for one residual block."""

    block_number: int
    normalization: RmsCache
    normalized: FloatTensor
    up_projection: FloatTensor
    gate_projection: FloatTensor
    gated_activation: FloatTensor
    next_residual_stream: FloatTensor


@final
@dataclass(frozen=True, slots=True)
class ActivationRecord:
    """Record forward state bound to one parameter generation and input batch."""

    numeric_mode: NumericMode
    capture_numeric_trace: bool
    parameter_generation_id: str
    configuration_sha256: str
    batch_identity: str
    input_tensor: FloatTensor
    output: FloatTensor
    blocks: tuple[BlockActivationRecord, ...]
    final_normalization: RmsCache
    final_normalized: FloatTensor
    _lifecycle_authority: _ActivationCacheAuthority
    cache_integrity_digest: str


type CacheTensor = FloatTensor | Float64Tensor


def require_batch_identity(value: object) -> str:
    """Return one exact canonical batch identity or refuse it before forward evaluation."""
    if type(value) is not str or _BATCH_IDENTITY.fullmatch(value) is None:
        raise CanonicalReferenceError("batch_identity must be a validated ASCII identifier")
    return value


def require_configuration_sha256(value: object) -> str:
    """Return one exact full-configuration identity for cache binding."""

    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise CanonicalReferenceError("configuration_sha256 must be lowercase SHA-256")
    return value


def _require_immutable_snapshot(
    value: object,
    dtype: type[np.float32] | type[np.float64],
    shape: tuple[int, ...],
    role: str,
) -> None:
    expected_dtype = np.dtype(dtype)
    if type(value) is not np.ndarray or value.dtype != expected_dtype or value.shape != shape:
        raise CanonicalReferenceError(
            f"{role} must be an exact NumPy {expected_dtype.name} tensor with shape {shape}"
        )
    if value.flags.writeable or not value.flags.c_contiguous:
        raise CanonicalReferenceError(f"{role} must be an immutable contiguous snapshot")
    backing: object = value
    while isinstance(backing, np.ndarray):
        backing = backing.base
    if type(backing) is not bytes:
        raise CanonicalReferenceError(f"{role} must have immutable bytes backing")


def _validate_rms_cache(cache: object, batch_size: int, width: int, role: str) -> None:
    if type(cache) is not RmsCache:
        raise CanonicalReferenceError(f"{role} must be an exact RmsCache")
    _require_immutable_snapshot(
        cache.residual_stream, np.float32, (batch_size, width), f"{role}.residual_stream"
    )
    _require_immutable_snapshot(cache.scale, np.float32, (width,), f"{role}.scale")
    _require_immutable_snapshot(
        cache.inverse_root_mean_square,
        np.float64,
        (batch_size,),
        f"{role}.inverse_root_mean_square",
    )


def _validate_block_record(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    block: object,
    expected_block_number: int,
) -> None:
    if type(block) is not BlockActivationRecord or block.block_number != expected_block_number:
        raise CanonicalReferenceError("forward cache block structure does not match configuration")
    prefix = block_prefix(expected_block_number)
    batch_size = workload_configuration.batch_size
    model_shape = (batch_size, configuration.model_width)
    intermediate_shape = (batch_size, configuration.intermediate_width)
    _validate_rms_cache(block.normalization, batch_size, configuration.model_width, prefix)
    _require_immutable_snapshot(block.normalized, np.float32, model_shape, f"{prefix}.normalized")
    for role, tensor in (
        ("up_projection", block.up_projection),
        ("gate_projection", block.gate_projection),
        ("gated_activation", block.gated_activation),
    ):
        _require_immutable_snapshot(tensor, np.float32, intermediate_shape, f"{prefix}.{role}")
    _require_immutable_snapshot(
        block.next_residual_stream,
        np.float32,
        model_shape,
        f"{prefix}.next_residual_stream",
    )


def _retained_cache_tensors(record: ActivationRecord) -> tuple[tuple[str, CacheTensor], ...]:
    tensors: list[tuple[str, CacheTensor]] = [
        ("input_tensor", record.input_tensor),
        ("output", record.output),
    ]
    for block in record.blocks:
        prefix = block_prefix(block.block_number)
        tensors.extend(
            (
                (f"{prefix}.normalization.residual_stream", block.normalization.residual_stream),
                (f"{prefix}.normalization.scale", block.normalization.scale),
                (
                    f"{prefix}.normalization.inverse_root_mean_square",
                    block.normalization.inverse_root_mean_square,
                ),
                (f"{prefix}.normalized", block.normalized),
                (f"{prefix}.up_projection", block.up_projection),
                (f"{prefix}.gate_projection", block.gate_projection),
                (f"{prefix}.gated_activation", block.gated_activation),
                (f"{prefix}.next_residual_stream", block.next_residual_stream),
            )
        )
    tensors.extend(
        (
            ("final_normalization.residual_stream", record.final_normalization.residual_stream),
            ("final_normalization.scale", record.final_normalization.scale),
            (
                "final_normalization.inverse_root_mean_square",
                record.final_normalization.inverse_root_mean_square,
            ),
            ("final_normalized", record.final_normalized),
        )
    )
    return tuple(tensors)


def _activation_record_integrity_digest(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    record: ActivationRecord,
) -> str:
    digest = hashlib.sha256(b"kamerton.activation-record-integrity/v1\0")
    fields = (
        ("numeric_mode", record.numeric_mode),
        ("capture_numeric_trace", "true" if record.capture_numeric_trace else "false"),
        ("parameter_generation_id", record.parameter_generation_id),
        ("configuration_sha256", record.configuration_sha256),
        ("batch_identity", record.batch_identity),
        ("batch_size", str(workload_configuration.batch_size)),
        ("input_width", str(configuration.input_width)),
        ("model_width", str(configuration.model_width)),
        ("intermediate_width", str(configuration.intermediate_width)),
        ("block_count", str(configuration.block_count)),
        ("output_width", str(configuration.output_width)),
        ("rms_epsilon", configuration.rms_epsilon.hex()),
        ("loss_identity", workload_configuration.loss_identity or "null"),
        ("output_bias", "true" if configuration.output_bias else "false"),
    )
    for name, value in fields:
        digest.update(f"{name}={value}\0".encode("ascii"))
    for role, tensor in _retained_cache_tensors(record):
        payload = tensor.tobytes(order="C")
        digest.update(role.encode("ascii"))
        digest.update(b"\0")
        digest.update(tensor.dtype.str.encode("ascii"))
        digest.update(b"\0")
        digest.update(",".join(str(dimension) for dimension in tensor.shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def validate_activation_record(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    record: ActivationRecord,
) -> None:
    """Refuse a cache whose exact structure, binding, or retained bytes have drifted."""
    if type(configuration) is not ModelConfiguration or type(record) is not ActivationRecord:
        raise CanonicalReferenceError("forward cache and configuration must use their exact types")
    checked_workload = _revalidate_workload_configuration(workload_configuration)
    require_numeric_mode(record.numeric_mode)
    if type(record.capture_numeric_trace) is not bool:
        raise CanonicalReferenceError("forward cache trace capture binding must be boolean")
    if (
        type(record.parameter_generation_id) is not str
        or _SHA256.fullmatch(record.parameter_generation_id) is None
        or type(record.configuration_sha256) is not str
        or _SHA256.fullmatch(record.configuration_sha256) is None
        or type(record.batch_identity) is not str
        or _BATCH_IDENTITY.fullmatch(record.batch_identity) is None
        or type(record._lifecycle_authority) is not _ActivationCacheAuthority
        or type(record.cache_integrity_digest) is not str
    ):
        raise CanonicalReferenceError("forward cache identity fields are invalid")
    if type(record.blocks) is not tuple or len(record.blocks) != configuration.block_count:
        raise CanonicalReferenceError("forward cache block count does not match configuration")
    _require_immutable_snapshot(
        record.input_tensor,
        np.float32,
        (checked_workload.batch_size, configuration.input_width),
        "input_tensor",
    )
    _require_immutable_snapshot(
        record.output,
        np.float32,
        (checked_workload.batch_size, configuration.output_width),
        "output",
    )
    for block_number, block in enumerate(record.blocks):
        _validate_block_record(configuration, checked_workload, block, block_number)
    _validate_rms_cache(
        record.final_normalization,
        checked_workload.batch_size,
        configuration.model_width,
        "final_normalization",
    )
    _require_immutable_snapshot(
        record.final_normalized,
        np.float32,
        (checked_workload.batch_size, configuration.model_width),
        "final_normalized",
    )
    expected_digest = _activation_record_integrity_digest(configuration, checked_workload, record)
    if not hmac.compare_digest(record.cache_integrity_digest, expected_digest):
        raise CanonicalReferenceError("forward cache integrity digest does not match its binding")


def seal_activation_record(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    record: ActivationRecord,
) -> ActivationRecord:
    """Bind an immutable cache record to its configuration and retained bytes."""
    return replace(
        record,
        cache_integrity_digest=_activation_record_integrity_digest(
            configuration, workload_configuration, record
        ),
    )


def validate_lifecycle_authority(
    record: ActivationRecord,
    authority: object,
) -> None:
    """Require a forward-result authority to be the cache's exact private authority."""
    if (
        type(authority) is not _ActivationCacheAuthority
        or authority is not record._lifecycle_authority
    ):
        raise CanonicalReferenceError(
            "forward result and activation record lifecycle authority differ"
        )


def consume_activation_record(record: ActivationRecord, authority: object) -> None:
    """Atomically claim the cache for its single matching backward evaluation."""
    validate_lifecycle_authority(record, authority)
    record._lifecycle_authority.consume()
