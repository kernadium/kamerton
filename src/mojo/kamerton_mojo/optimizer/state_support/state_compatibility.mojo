"""Closed OPT-STATE-001 compatibility derivation, encoding and comparison."""

from std.collections import List
from std.math import isfinite

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
)
from kamerton_mojo.configuration.canonical_json import _CanonicalJsonCursor
from kamerton_mojo.configuration.model_identity import _model_identity
from kamerton_mojo.configuration.serialization import (
    _format_configuration_number,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.optimizer.state_support.state_wire_cursor import (
    _expect,
    _read_ascii_string,
    _read_sha256,
)


# contract: OPT-STATE-001 exact maximal canonical projection.
comptime _MAXIMUM_COMPATIBILITY_BYTE_COUNT = UInt64(707)
comptime _PROJECTION_NAME = "optimizer_state_compatibility_sha256"
comptime _ALGORITHM_ID = "adamw_with_cohort_products_v1"
comptime _ENCODING_ID = "optimizer_state_tensorpack_and_ledger_v1"
comptime _ROLE_ASSIGNMENT_ID = "residual_swiglu_mlp_parameter_roles_v1"
comptime _COHORT_LAYOUT_ID = "residual_swiglu_mlp_update_cohorts_v1"
comptime _FREEZE_RESET_ID = "cohort_bias_correction_freeze_reset_v1"


@fieldwise_init
struct _OptimizerStateCompatibility(ImplicitlyCopyable):
    var model_sha256: String
    var optimizer_variant: String
    var master_dtype: String
    var beta_one: Float32
    var beta_two: Float32


def _codec_identity(variant: String) raises OptimizerStateError -> String:
    if variant == "adamw32":
        return "fp32_moment_tensors_v1"
    if variant == "hybrid_blockwise_adamw8bit":
        return "dynamic_blockwise_q8_moment_tensors_v1"
    raise OptimizerStateError.invalid_descriptor


def _derive_compatibility(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    execution: ExecutionConfiguration,
) raises OptimizerStateError -> _OptimizerStateCompatibility:
    var master_dtype = execution.master_data_type().identifier()
    if master_dtype != "fp32":
        raise OptimizerStateError.configuration
    var model_sha256: String
    try:
        model_sha256 = _model_identity(model)
    except _:
        raise OptimizerStateError.configuration
    var value = _OptimizerStateCompatibility(
        model_sha256,
        optimizer.optimizer_variant().identifier(),
        master_dtype,
        optimizer.beta_one(),
        optimizer.beta_two(),
    )
    _validate_compatibility(value, OptimizerStateError.configuration)
    return value


def _validate_compatibility(
    value: _OptimizerStateCompatibility,
    refusal: OptimizerStateError,
) raises OptimizerStateError:
    if (
        not _is_lowercase_sha256(value.model_sha256)
        or value.master_dtype != "fp32"
        or not isfinite(value.beta_one)
        or value.beta_one < 0
        or value.beta_one >= 1
        or not isfinite(value.beta_two)
        or value.beta_two < 0
        or value.beta_two >= 1
        or (
            value.optimizer_variant != "adamw32"
            and value.optimizer_variant != "hybrid_blockwise_adamw8bit"
        )
    ):
        raise refusal


def _encode_compatibility(
    value: _OptimizerStateCompatibility,
) raises OptimizerStateError -> List[UInt8]:
    _validate_compatibility(value, OptimizerStateError.invalid_descriptor)
    var beta_one: String
    var beta_two: String
    try:
        beta_one = _format_configuration_number(Float64(value.beta_one))
        beta_two = _format_configuration_number(Float64(value.beta_two))
    except _:
        raise OptimizerStateError.invalid_descriptor
    var text = (
        '{"beta_one":'
        + beta_one
        + ',"beta_two":'
        + beta_two
        + ',"bias_correction_freeze_reset_semantics_id":"'
        + _FREEZE_RESET_ID
        + '","master_dtype":"'
        + value.master_dtype
        + '","model_sha256":"'
        + value.model_sha256
        + '","optimizer_algorithm_id":"'
        + _ALGORITHM_ID
        + '","optimizer_state_codec_id":"'
        + _codec_identity(value.optimizer_variant)
        + '","optimizer_state_encoding_id":"'
        + _ENCODING_ID
        + '","optimizer_variant":"'
        + value.optimizer_variant
        + '","parameter_cohort_layout_id":"'
        + _COHORT_LAYOUT_ID
        + '","parameter_role_assignment_id":"'
        + _ROLE_ASSIGNMENT_ID
        + '","projection_name":"'
        + _PROJECTION_NAME
        + '"}'
    )
    if UInt64(len(text.as_bytes())) > _MAXIMUM_COMPATIBILITY_BYTE_COUNT:
        raise OptimizerStateError.invalid_descriptor
    var bytes = List[UInt8]()
    for byte in text.as_bytes():
        bytes.append(byte)
    return bytes^


def _compatibility_sha256(
    value: _OptimizerStateCompatibility,
) raises OptimizerStateError -> String:
    var bytes = _encode_compatibility(value)
    try:
        return _sha256_hex(bytes)
    except _:
        raise OptimizerStateError.allocation_failed


def _read_beta(
    bytes: List[UInt8], mut offset: Int
) raises OptimizerStateError -> Float32:
    var token = List[UInt8]()
    while offset < len(bytes) and bytes[offset] != UInt8(ord(",")):
        token.append(bytes[offset])
        offset += 1
    var value: Float64
    var finished: Bool
    try:
        var cursor = _CanonicalJsonCursor(token)
        value = cursor.finite_number()
        finished = cursor.finished()
    except _:
        raise OptimizerStateError.invalid_descriptor
    var materialized = Float32(value)
    if (
        not finished
        or value < 0
        or value >= 1
        or Float64(materialized) != value
    ):
        raise OptimizerStateError.invalid_descriptor
    return materialized


def _require_string(
    bytes: List[UInt8],
    mut offset: Int,
    name: String,
    value: String,
) raises OptimizerStateError:
    _expect(
        bytes,
        offset,
        ',"' + name + '":"' + value + '"',
        OptimizerStateError.invalid_descriptor,
    )


def _decode_compatibility(
    bytes: List[UInt8], mut offset: Int
) raises OptimizerStateError -> _OptimizerStateCompatibility:
    var start = offset
    _expect(
        bytes, offset, '{"beta_one":', OptimizerStateError.invalid_descriptor
    )
    var beta_one = _read_beta(bytes, offset)
    _expect(
        bytes, offset, ',"beta_two":', OptimizerStateError.invalid_descriptor
    )
    var beta_two = _read_beta(bytes, offset)
    _require_string(
        bytes,
        offset,
        "bias_correction_freeze_reset_semantics_id",
        _FREEZE_RESET_ID,
    )
    _require_string(bytes, offset, "master_dtype", "fp32")
    _expect(
        bytes,
        offset,
        ',"model_sha256":',
        OptimizerStateError.invalid_descriptor,
    )
    var model_sha256 = _read_sha256(
        bytes, offset, OptimizerStateError.invalid_descriptor
    )
    _require_string(bytes, offset, "optimizer_algorithm_id", _ALGORITHM_ID)
    _expect(
        bytes,
        offset,
        ',"optimizer_state_codec_id":',
        OptimizerStateError.invalid_descriptor,
    )
    var codec = _read_ascii_string(
        bytes, offset, OptimizerStateError.invalid_descriptor
    )
    _require_string(bytes, offset, "optimizer_state_encoding_id", _ENCODING_ID)
    _expect(
        bytes,
        offset,
        ',"optimizer_variant":',
        OptimizerStateError.invalid_descriptor,
    )
    var variant = _read_ascii_string(
        bytes, offset, OptimizerStateError.invalid_descriptor
    )
    if codec != _codec_identity(variant):
        raise OptimizerStateError.invalid_descriptor
    _require_string(
        bytes, offset, "parameter_cohort_layout_id", _COHORT_LAYOUT_ID
    )
    _require_string(
        bytes, offset, "parameter_role_assignment_id", _ROLE_ASSIGNMENT_ID
    )
    _require_string(bytes, offset, "projection_name", _PROJECTION_NAME)
    _expect(bytes, offset, "}", OptimizerStateError.invalid_descriptor)
    if UInt64(offset - start) > _MAXIMUM_COMPATIBILITY_BYTE_COUNT:
        raise OptimizerStateError.invalid_descriptor
    return _OptimizerStateCompatibility(
        model_sha256, variant, "fp32", beta_one, beta_two
    )


def _require_compatible(
    source: _OptimizerStateCompatibility,
    target: _OptimizerStateCompatibility,
) raises OptimizerStateError:
    # Closed semantic fields already authenticated; compare variable fields in NAMESPACE order.
    if source.model_sha256 != target.model_sha256:
        raise OptimizerStateError.incompatible_model_sha256
    if source.optimizer_variant != target.optimizer_variant:
        raise OptimizerStateError.incompatible_optimizer_variant
    if source.master_dtype != target.master_dtype:
        raise OptimizerStateError.incompatible_master_dtype
    if source.beta_one != target.beta_one:
        raise OptimizerStateError.incompatible_beta_one
    if source.beta_two != target.beta_two:
        raise OptimizerStateError.incompatible_beta_two
