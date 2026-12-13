"""TensorPack projection of the complete activation_cache_v1 snapshot."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final, TypedDict, Unpack

import numpy as np

from ...configuration import ModelConfiguration, WorkloadConfiguration
from ...data_type import NumericMode, require_numeric_mode
from ...engine import block_prefix
from ...engine.activation_cache import (
    ActivationRecord,
    require_batch_identity,
    validate_activation_record,
)
from ...errors import CanonicalReferenceError
from ...tensorpack import TensorDType, TensorRecord

_PROTOCOL_CONTRACT: Final = b"kamerton:engine_protocol:1.0"
_SNAPSHOT_TYPE: Final = b"activation_cache_v1"
_SHA256 = re.compile(rb"[0-9a-f]{64}\Z", flags=re.ASCII)
_SHA256_TEXT = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_BLOCK_TENSOR_FIELDS: Final = (
    "normalized",
    "up_projection",
    "gate_projection",
    "gated_activation",
    "next_residual_stream",
)


class _ActivationCacheValidationArguments(TypedDict):
    numeric_mode: NumericMode
    capture_numeric_trace: bool
    batch_identity: str
    parameter_generation_id: str
    configuration_sha256: str


def _bytes_record(name: str, payload: bytes) -> TensorRecord:
    if not payload:
        raise CanonicalReferenceError(f"activation-cache metadata {name} must be nonempty")
    return TensorRecord(name=name, dtype=TensorDType.UINT8, shape=(len(payload),), payload=payload)


def _float_record(name: str, value: np.ndarray, numeric_mode: NumericMode) -> TensorRecord:
    if value.dtype == np.dtype(np.float64):
        if not bool(np.isfinite(value).all()):
            raise CanonicalReferenceError(f"activation-cache tensor {name} must be finite")
        return TensorRecord(
            name=name,
            dtype=TensorDType.FP64,
            shape=value.shape,
            payload=value.astype("<f8", copy=False).tobytes(order="C"),
        )
    if value.dtype != np.dtype(np.float32) or not bool(np.isfinite(value).all()):
        raise CanonicalReferenceError(f"activation-cache tensor {name} must be finite binary32")
    payload = value.astype("<f4", copy=False).tobytes(order="C")
    if numeric_mode == "fp32":
        return TensorRecord(name=name, dtype=TensorDType.FP32, shape=value.shape, payload=payload)
    bits = np.frombuffer(payload, dtype="<u4")
    if bool((bits & np.uint32(0xFFFF)).any()):
        raise CanonicalReferenceError(
            f"activation-cache tensor {name} is not an exact bfloat16 store"
        )
    return TensorRecord(
        name=name,
        dtype=TensorDType.BF16,
        shape=value.shape,
        payload=(bits >> np.uint32(16)).astype("<u2").tobytes(order="C"),
    )


def _rms_tensors(
    prefix: str, residual_stream: np.ndarray, scale: np.ndarray, inverse_rms: np.ndarray
) -> tuple[tuple[str, np.ndarray], ...]:
    return (
        (f"{prefix}.residual_stream", residual_stream),
        (f"{prefix}.scale", scale),
        (f"{prefix}.inverse_root_mean_square", inverse_rms),
    )


def _cache_tensors(record: ActivationRecord) -> tuple[tuple[str, np.ndarray], ...]:
    values: list[tuple[str, np.ndarray]] = [
        ("input_tensor", record.input_tensor),
        ("output", record.output),
    ]
    for block in record.blocks:
        prefix = block_prefix(block.block_number)
        norm = block.normalization
        values.extend(
            _rms_tensors(
                f"{prefix}.normalization",
                norm.residual_stream,
                norm.scale,
                norm.inverse_root_mean_square,
            )
        )
        values.extend((f"{prefix}.{name}", getattr(block, name)) for name in _BLOCK_TENSOR_FIELDS)
    final = record.final_normalization
    values.extend(
        _rms_tensors(
            "final_normalization",
            final.residual_stream,
            final.scale,
            final.inverse_root_mean_square,
        )
    )
    values.append(("final_normalized", record.final_normalized))
    return tuple(values)


def activation_cache_records(
    graph_configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    record: ActivationRecord,
) -> tuple[TensorRecord, ...]:
    """Map one validated cache without serializing its process-local one-use authority."""

    validate_activation_record(graph_configuration, workload_configuration, record)
    metadata = (
        _bytes_record("metadata.batch_identity", record.batch_identity.encode("ascii")),
        TensorRecord(
            name="metadata.capture_numeric_trace",
            dtype=TensorDType.UINT8,
            shape=(),
            payload=bytes((int(record.capture_numeric_trace),)),
        ),
        _bytes_record(
            "metadata.cache_integrity_digest", record.cache_integrity_digest.encode("ascii")
        ),
        _bytes_record("metadata.configuration_sha256", record.configuration_sha256.encode("ascii")),
        _bytes_record("metadata.numeric_mode", record.numeric_mode.encode("ascii")),
        _bytes_record(
            "metadata.parameter_generation_id",
            record.parameter_generation_id.encode("ascii"),
        ),
        _bytes_record("metadata.protocol_contract_id", _PROTOCOL_CONTRACT),
        _bytes_record("metadata.snapshot_type", _SNAPSHOT_TYPE),
    )
    tensors = tuple(
        _float_record(name, value, record.numeric_mode) for name, value in _cache_tensors(record)
    )
    return (*metadata, *tensors)


def _record_map(records: tuple[TensorRecord, ...]) -> Mapping[str, TensorRecord]:
    if type(records) is not tuple or not all(type(record) is TensorRecord for record in records):
        raise CanonicalReferenceError(
            "activation-cache records must be an exact TensorRecord tuple"
        )
    by_name = {record.name: record for record in records}
    if len(by_name) != len(records):
        raise CanonicalReferenceError("activation-cache record names must be unique")
    return by_name


def _metadata(by_name: Mapping[str, TensorRecord], name: str) -> bytes:
    try:
        record = by_name[f"metadata.{name}"]
    except KeyError as error:
        raise CanonicalReferenceError(f"activation-cache metadata omits {name}") from error
    if record.dtype is not TensorDType.UINT8 or record.shape != (len(record.payload),):
        raise CanonicalReferenceError(
            f"activation-cache metadata {name} has the wrong dtype or shape"
        )
    return record.payload


def _expected_tensor_layout(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    mode: NumericMode,
) -> dict[str, tuple[TensorDType, tuple[int, ...]]]:
    stored_dtype = TensorDType.BF16 if mode == "bf16" else TensorDType.FP32
    batch = workload_configuration.batch_size
    model_shape = (batch, configuration.model_width)
    intermediate_shape = (batch, configuration.intermediate_width)
    layout: dict[str, tuple[TensorDType, tuple[int, ...]]] = {
        "input_tensor": (stored_dtype, (batch, configuration.input_width)),
        "output": (stored_dtype, (batch, configuration.output_width)),
    }
    for block_number in range(configuration.block_count):
        prefix = block_prefix(block_number)
        layout.update(
            {
                f"{prefix}.normalization.residual_stream": (stored_dtype, model_shape),
                f"{prefix}.normalization.scale": (stored_dtype, (configuration.model_width,)),
                f"{prefix}.normalization.inverse_root_mean_square": (
                    TensorDType.FP64,
                    (batch,),
                ),
                f"{prefix}.normalized": (stored_dtype, model_shape),
                f"{prefix}.up_projection": (stored_dtype, intermediate_shape),
                f"{prefix}.gate_projection": (stored_dtype, intermediate_shape),
                f"{prefix}.gated_activation": (stored_dtype, intermediate_shape),
                f"{prefix}.next_residual_stream": (stored_dtype, model_shape),
            }
        )
    layout.update(
        {
            "final_normalization.residual_stream": (stored_dtype, model_shape),
            "final_normalization.scale": (stored_dtype, (configuration.model_width,)),
            "final_normalization.inverse_root_mean_square": (TensorDType.FP64, (batch,)),
            "final_normalized": (stored_dtype, model_shape),
        }
    )
    return layout


def _validate_tensor_records(
    by_name: Mapping[str, TensorRecord],
    layout: Mapping[str, tuple[TensorDType, tuple[int, ...]]],
) -> None:
    for name, (dtype, shape) in layout.items():
        record = by_name[name]
        if record.dtype is not dtype or record.shape != shape:
            raise CanonicalReferenceError(
                f"activation-cache tensor {name} has the wrong dtype or shape"
            )
        if dtype is TensorDType.FP64:
            finite = np.isfinite(np.frombuffer(record.payload, dtype="<f8"))
        elif dtype is TensorDType.FP32:
            finite = np.isfinite(np.frombuffer(record.payload, dtype="<f4"))
        else:
            codes = np.frombuffer(record.payload, dtype="<u2")
            finite = (codes & np.uint16(0x7F80)) != np.uint16(0x7F80)
        if not bool(finite.all()):
            raise CanonicalReferenceError(
                f"activation-cache tensor {name} contains non-finite values"
            )


def validate_activation_cache_records(
    graph_configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    records: tuple[TensorRecord, ...],
    **arguments: Unpack[_ActivationCacheValidationArguments],
) -> None:
    """Validate the complete closed snapshot inventory after TensorPack authentication."""

    if frozenset(arguments) != frozenset(_ActivationCacheValidationArguments.__required_keys__):
        raise CanonicalReferenceError(
            "activation-cache validation arguments are incomplete or unknown"
        )
    if type(graph_configuration) is not ModelConfiguration:
        raise CanonicalReferenceError("graph_configuration must be an exact ModelConfiguration")
    checked_mode = require_numeric_mode(arguments["numeric_mode"])
    checked_batch_identity = require_batch_identity(arguments["batch_identity"])
    capture_numeric_trace = arguments["capture_numeric_trace"]
    if type(capture_numeric_trace) is not bool:
        raise CanonicalReferenceError("capture_numeric_trace must be a boolean")
    if (
        type(arguments["parameter_generation_id"]) is not str
        or _SHA256_TEXT.fullmatch(arguments["parameter_generation_id"]) is None
        or type(arguments["configuration_sha256"]) is not str
        or _SHA256_TEXT.fullmatch(arguments["configuration_sha256"]) is None
    ):
        raise CanonicalReferenceError(
            "parameter_generation_id and configuration_sha256 must be lowercase SHA-256"
        )
    parameter_generation_id = arguments["parameter_generation_id"]
    configuration_sha256 = arguments["configuration_sha256"]
    by_name = _record_map(records)
    expected_metadata = {
        "batch_identity": checked_batch_identity.encode("ascii"),
        "cache_integrity_digest": None,
        "configuration_sha256": configuration_sha256.encode("ascii"),
        "numeric_mode": checked_mode.encode("ascii"),
        "parameter_generation_id": parameter_generation_id.encode("ascii"),
        "protocol_contract_id": _PROTOCOL_CONTRACT,
        "snapshot_type": _SNAPSHOT_TYPE,
    }
    for name, expected in expected_metadata.items():
        observed = _metadata(by_name, name)
        if expected is not None and observed != expected:
            raise CanonicalReferenceError(f"activation-cache metadata {name} mismatched")
    if _SHA256.fullmatch(_metadata(by_name, "cache_integrity_digest")) is None:
        raise CanonicalReferenceError("activation-cache integrity digest is invalid")
    capture = by_name.get("metadata.capture_numeric_trace")
    if capture != TensorRecord(
        name="metadata.capture_numeric_trace",
        dtype=TensorDType.UINT8,
        shape=(),
        payload=bytes((int(capture_numeric_trace),)),
    ):
        raise CanonicalReferenceError("activation-cache trace binding mismatched")
    layout = _expected_tensor_layout(graph_configuration, workload_configuration, checked_mode)
    expected_names = {
        *layout,
        *(f"metadata.{name}" for name in expected_metadata),
        "metadata.capture_numeric_trace",
    }
    if set(by_name) != expected_names:
        raise CanonicalReferenceError("activation-cache tensor inventory is incomplete or unknown")
    _validate_tensor_records(by_name, layout)
