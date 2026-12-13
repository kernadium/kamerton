"""Independent moment readback and registry distances for pinned optimizer testimony."""

import hashlib
from collections.abc import Mapping
from math import prod
from typing import Final

import numpy as np
import torch

from kamerton_canonical.configuration import ModelConfiguration, OptimizerVariant
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import ParameterSpec, parameter_specs, validate_parameters
from kamerton_canonical.optimizer.state_persistence._codebook_data import (
    SIGNED_FIRST_MOMENT_CODEBOOK_WORD_HEX,
    UNSIGNED_SECOND_MOMENT_CODEBOOK_WORD_HEX,
)
from kamerton_canonical.optimizer.state_persistence.codec import BlockwiseMomentEncoding
from kamerton_canonical.optimizer.state_persistence.storage import (
    AdamW32Payload,
    HybridBlockwiseAdamW8bitPayload,
    OptimizerPayload,
    StoredMoment,
)
from witnesses.pytorch_witnesses.pytorch_forward import WitnessDtype

type Float64Registry = Mapping[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]]

# Contract: OPT-STATE-001's persisted-format block size, matrix threshold and exact tables.
_BLOCK_SIZE: Final = 256
_MATRIX_THRESHOLD: Final = 4096
_SIGNED_TABLE_SHA256: Final = "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c"
_UNSIGNED_TABLE_SHA256: Final = "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821"


def _readback_codebook(*, second: bool) -> FloatTensor:
    """Authenticate shared format data without consuming canonical codec arithmetic."""

    words = (
        UNSIGNED_SECOND_MOMENT_CODEBOOK_WORD_HEX
        if second
        else SIGNED_FIRST_MOMENT_CODEBOOK_WORD_HEX
    )
    payload = b"".join(int(word, 16).to_bytes(4, "little") for word in words.split())
    expected = _UNSIGNED_TABLE_SHA256 if second else _SIGNED_TABLE_SHA256
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("optimizer witness codebook payload identity differs")
    return np.frombuffer(payload, dtype="<f4")


def _readback_q8(
    value: BlockwiseMomentEncoding, spec: ParameterSpec, *, second: bool
) -> FloatTensor:
    # Two adjacent halfway cases distinguish nearest-even from every directed rounding mode.
    # The tiny operand follows the same widen/product/store path to detect DAZ and FTZ.
    halfway = np.asarray([0x3FF0000010000000, 0x3FF0000030000000], dtype=np.uint64)
    stores = halfway.view(np.float64).astype(np.float32).view(np.uint32)
    tiny = np.asarray([1], dtype=np.uint32).view(np.float32).astype(np.float64)
    tiny_store = (tiny * np.float64(1.0)).astype(np.float32).view(np.uint32)
    if stores.tolist() != [0x3F800000, 0x3F800002] or tiny_store.tolist() != [1]:
        raise ValueError("optimizer witness q8 readback requires RNE and preserved subnormals")
    # Reuse only the stored-format validator, not canonical decoding or its rounding helpers.
    encoding = BlockwiseMomentEncoding(
        kind=value.kind, moment_code=value.moment_code, moment_scale=value.moment_scale
    )
    expected_kind = "unsigned_second_moment" if second else "signed_first_moment"
    if encoding.kind != expected_kind or encoding.moment_code.shape != spec.shape:
        raise ValueError("optimizer witness q8 moment has the wrong kind or shape")
    table = _readback_codebook(second=second)
    codes = encoding.moment_code.reshape(-1)
    scales = encoding.moment_scale[np.arange(codes.size) // _BLOCK_SIZE]
    # Derived: two binary32 significands have at most 48 product bits, exactly representable
    # in binary64 even for subnormal operands. The cast is the sole binary32 RNE store.
    return (
        (scales.astype(np.float64) * table[codes].astype(np.float64))
        .astype(np.float32)
        .reshape(spec.shape)
    )


def _readback_moments(
    specs: tuple[ParameterSpec, ...],
    mapping: Mapping[str, StoredMoment],
    *,
    hybrid: bool,
    second: bool,
) -> dict[str, FloatTensor]:
    if not isinstance(mapping, Mapping) or tuple(mapping) != tuple(spec.name for spec in specs):
        raise ValueError("optimizer witness moment names or order differ")
    converted: dict[str, FloatTensor] = {}
    for spec in specs:
        value = mapping[spec.name]
        eligible = hybrid and spec.kind == "matrix_weight" and prod(spec.shape) >= _MATRIX_THRESHOLD
        if eligible:
            if type(value) is not BlockwiseMomentEncoding:
                raise ValueError("optimizer witness eligible moment requires q8 storage")
            tensor = _readback_q8(value, spec, second=second)
        else:
            if not isinstance(value, np.ndarray) or value.dtype != np.dtype(np.float32):
                raise ValueError("optimizer witness moment requires fp32 storage")
            tensor = value.copy()
        if tensor.shape != spec.shape or not bool(np.isfinite(tensor).all()):
            raise ValueError("optimizer witness moment has wrong shape or non-finite values")
        if second and bool((tensor < 0).any()):
            raise ValueError("optimizer witness second moment must be nonnegative")
        converted[spec.name] = tensor
    return converted


def independent_moment_registries(
    *,
    configuration: ModelConfiguration,
    optimizer_variant: OptimizerVariant,
    payload: OptimizerPayload,
) -> tuple[dict[str, FloatTensor], dict[str, FloatTensor]]:
    """Read both stored moment registries without canonical numerical decoding.

    This independently checks representation readback, not encoding or optimizer transitions.
    """

    expected_types: dict[str, type[AdamW32Payload] | type[HybridBlockwiseAdamW8bitPayload]] = {
        "adamw32": AdamW32Payload,
        "hybrid_blockwise_adamw8bit": HybridBlockwiseAdamW8bitPayload,
    }
    expected_type = expected_types.get(optimizer_variant)
    if expected_type is None or type(payload) is not expected_type:
        raise ValueError("optimizer witness payload does not match its variant")
    specs = parameter_specs(configuration)
    return (
        _readback_moments(
            specs,
            payload.first_moment,
            hybrid=optimizer_variant == "hybrid_blockwise_adamw8bit",
            second=False,
        ),
        _readback_moments(
            specs,
            payload.second_moment,
            hybrid=optimizer_variant == "hybrid_blockwise_adamw8bit",
            second=True,
        ),
    )


def canonical_registry_as_float64(
    configuration: ModelConfiguration, registry: Mapping[str, FloatTensor]
) -> dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]]:
    """Validate and widen one canonical fp32 registry for diagnostic subtraction."""

    validated = validate_parameters(configuration, registry)
    return {name: tensor.astype(np.float64) for name, tensor in validated.items()}


def torch_registry_as_float64(
    configuration: ModelConfiguration,
    registry: Mapping[str, torch.Tensor],
    dtype_identity: WitnessDtype,
) -> dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]]:
    """Validate and widen one pinned CPU Torch registry for diagnostic subtraction."""

    expected_dtype = torch.float32 if dtype_identity == "float32" else torch.float64
    specs = parameter_specs(configuration)
    if tuple(registry) != tuple(spec.name for spec in specs):
        raise ValueError("witness registry names or order do not match the canonical registry")
    converted: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]] = {}
    for spec in specs:
        tensor = registry[spec.name]
        if tensor.device.type != "cpu" or tensor.dtype != expected_dtype:
            raise ValueError("witness registry has the wrong device or dtype")
        if tuple(tensor.shape) != spec.shape or not bool(torch.isfinite(tensor).all()):
            raise ValueError("witness registry has the wrong shape or non-finite values")
        converted[spec.name] = tensor.detach().numpy().astype(np.float64)
    return converted


def maximum_absolute_delta(left: Float64Registry, right: Float64Registry) -> float:
    """Return the maximum elementwise absolute distance across one matched registry pair."""

    return max(float(np.max(np.abs(left[name] - right[name]))) for name in left)
