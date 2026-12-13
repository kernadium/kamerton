"""GRAPH-001 forward orchestration under the fp32 and bf16 NUMERICS-001 stores."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import final

import numpy as np

from ..configuration import ModelConfiguration, WorkloadConfiguration
from ..configuration.workload import _revalidate_workload_configuration
from ..data_type import (
    FloatTensor,
    NumericMode,
    immutable_float_tensor,
    require_finite,
    require_numeric_mode,
    require_tensor,
)
from ..errors import CanonicalReferenceError
from ..kernels import RmsCache, rms_norm
from ..kernels.operators import (
    AddTraceRoute,
    LinearTraceRoute,
    NumericContext,
    NumericTrace,
    NumericTraceRecorder,
    RmsTraceRoute,
    add_activations,
    dense_forward,
    matrix_multiplication,
    store_activation,
)
from ..kernels.swiglu import SwiGLUTraceRoute, swiglu_forward
from .activation_cache import (
    ActivationRecord,
    BlockActivationRecord,
    _ActivationCacheAuthority,
    require_batch_identity,
    require_configuration_sha256,
    seal_activation_record,
)
from .registry import (
    block_prefix,
    parameter_fingerprint,
    parameter_generation_id,
    validate_parameters,
)


@final
@dataclass(frozen=True, slots=True)
class ForwardNumericRequest:
    """Select one validated store mode and whether raw numeric evidence is retained."""

    numeric_mode: NumericMode = "fp32"
    capture_numeric_trace: bool = False

    def __post_init__(self) -> None:
        require_numeric_mode(self.numeric_mode)
        if type(self.capture_numeric_trace) is not bool:
            raise CanonicalReferenceError("capture_numeric_trace must be a boolean")


_DEFAULT_FORWARD_NUMERIC_REQUEST = ForwardNumericRequest()


def _validate_forward_request_fields(
    batch_identity: object,
    configuration_sha256: object,
    numeric_request: object,
) -> tuple[str, str, ForwardNumericRequest]:
    if type(numeric_request) is not ForwardNumericRequest:
        raise CanonicalReferenceError("numeric_request must be an exact ForwardNumericRequest")
    return (
        require_batch_identity(batch_identity),
        require_configuration_sha256(configuration_sha256),
        numeric_request,
    )


@final
@dataclass(frozen=True, slots=True)
class ForwardEvaluationRequest:
    """Bind one evaluated forward pass to identity, numeric, and cache selections."""

    batch_identity: str
    configuration_sha256: str
    numeric_request: ForwardNumericRequest
    retain_activation_cache: bool

    def __post_init__(self) -> None:
        _validate_forward_request_fields(
            self.batch_identity,
            self.configuration_sha256,
            self.numeric_request,
        )
        if type(self.retain_activation_cache) is not bool:
            raise CanonicalReferenceError("retain_activation_cache must be a boolean")


@final
@dataclass(frozen=True, slots=True)
class CachedForwardRequest:
    """Bind one necessarily cached forward pass to identity and numeric selections."""

    batch_identity: str
    configuration_sha256: str
    numeric_request: ForwardNumericRequest = _DEFAULT_FORWARD_NUMERIC_REQUEST

    def __post_init__(self) -> None:
        _validate_forward_request_fields(
            self.batch_identity,
            self.configuration_sha256,
            self.numeric_request,
        )


@final
@dataclass(frozen=True, slots=True)
class ForwardResult:
    """Carry a prediction with its bound mode, raw trace request, and activation record."""

    output: FloatTensor
    numeric_mode: NumericMode
    capture_numeric_trace: bool
    numeric_trace: NumericTrace | None
    activation_record: ActivationRecord
    _lifecycle_authority: _ActivationCacheAuthority


@final
@dataclass(frozen=True, slots=True)
class ForwardEvaluation:
    """Carry one phase evaluation with an optional retained backward result."""

    output: FloatTensor
    numeric_trace: NumericTrace | None
    cached_result: ForwardResult | None


@final
@dataclass(frozen=True, slots=True)
class _ForwardExecutionContext:
    numeric: NumericContext
    retain_activation_cache: bool


@final
@dataclass(frozen=True, slots=True)
class _PreparedForward:
    workload: WorkloadConfiguration
    parameters: Mapping[str, FloatTensor]
    input_tensor: FloatTensor
    execution: _ForwardExecutionContext
    batch_identity: str
    configuration_sha256: str
    parameter_generation_id: str


def _prepare_forward(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    parameters: Mapping[str, FloatTensor],
    input_tensor: FloatTensor,
    request: ForwardEvaluationRequest,
) -> _PreparedForward:
    if type(request) is not ForwardEvaluationRequest:
        raise CanonicalReferenceError("request must be an exact ForwardEvaluationRequest")
    checked_batch_identity, checked_configuration_sha256, numeric_request = (
        _validate_forward_request_fields(
            request.batch_identity,
            request.configuration_sha256,
            request.numeric_request,
        )
    )
    checked_workload = _revalidate_workload_configuration(workload_configuration)
    retain_activation_cache = request.retain_activation_cache
    if type(retain_activation_cache) is not bool:
        raise CanonicalReferenceError("retain_activation_cache must be a boolean")
    recorder = NumericTraceRecorder() if numeric_request.capture_numeric_trace else None
    context = NumericContext(numeric_request.numeric_mode, recorder)
    validated = validate_parameters(configuration, parameters)
    expected_shape = (checked_workload.batch_size, configuration.input_width)
    checked_input = require_tensor(input_tensor, np.float32, expected_shape, "input")
    require_finite(checked_input, "input")
    compute_input = store_activation(
        checked_input.astype(np.float64), numeric_request.numeric_mode, recorder, "input"
    )
    return _PreparedForward(
        checked_workload,
        validated,
        compute_input,
        _ForwardExecutionContext(context, retain_activation_cache),
        checked_batch_identity,
        checked_configuration_sha256,
        parameter_generation_id(parameters),
    )


def _block_forward(
    configuration: ModelConfiguration,
    parameters: Mapping[str, FloatTensor],
    block_number: int,
    residual_stream: FloatTensor,
    execution: _ForwardExecutionContext,
) -> tuple[FloatTensor, BlockActivationRecord | None]:
    context = execution.numeric
    prefix = block_prefix(block_number)
    residual_source_site = (
        "input_projection"
        if block_number == 0
        else f"{block_prefix(block_number - 1)}.next_residual_stream"
    )
    normalized, normalization_record = rms_norm(
        residual_stream,
        parameters[f"{prefix}.normalization_scale"],
        configuration.rms_epsilon,
        context=context,
        route=RmsTraceRoute(
            f"{prefix}.normalized",
            residual_source_site,
            execution.retain_activation_cache,
        ),
    )
    up_projection = matrix_multiplication(
        normalized,
        parameters[f"{prefix}.up_projection.weight"],
        context,
        f"{prefix}.up_projection",
        f"{prefix}.normalized",
    )
    gate_projection = matrix_multiplication(
        normalized,
        parameters[f"{prefix}.gate_projection.weight"],
        context,
        f"{prefix}.gate_projection",
        f"{prefix}.normalized",
    )
    gated_activation = swiglu_forward(
        up_projection, gate_projection, context, SwiGLUTraceRoute(prefix)
    )
    block_delta = matrix_multiplication(
        gated_activation,
        parameters[f"{prefix}.down_projection.weight"],
        context,
        f"{prefix}.block_delta",
        f"{prefix}.gated_activation",
    )
    next_residual_stream = add_activations(
        residual_stream,
        block_delta,
        context,
        AddTraceRoute(
            f"{prefix}.next_residual_stream",
            "residual_add",
            (residual_source_site, f"{prefix}.block_delta"),
        ),
    )
    if not execution.retain_activation_cache:
        return next_residual_stream, None
    if normalization_record is None:
        raise AssertionError("cache-retaining block did not construct its RMS cache")
    return (
        next_residual_stream,
        BlockActivationRecord(
            block_number,
            normalization_record,
            immutable_float_tensor(normalized),
            immutable_float_tensor(up_projection),
            immutable_float_tensor(gate_projection),
            immutable_float_tensor(gated_activation),
            immutable_float_tensor(next_residual_stream),
        ),
    )


def _output_forward(
    configuration: ModelConfiguration,
    parameters: Mapping[str, FloatTensor],
    final_normalized: FloatTensor,
    context: NumericContext,
) -> FloatTensor:
    if configuration.output_bias:
        return dense_forward(
            final_normalized,
            parameters["output_projection.weight"],
            parameters["output_projection.bias"],
            context,
            LinearTraceRoute("output_projection", "final_normalization"),
        )
    return matrix_multiplication(
        final_normalized,
        parameters["output_projection.weight"],
        context,
        "output_projection",
        "final_normalization",
    )


def _final_normalization(
    configuration: ModelConfiguration,
    parameters: Mapping[str, FloatTensor],
    residual_stream: FloatTensor,
    execution: _ForwardExecutionContext,
) -> tuple[FloatTensor, RmsCache | None]:
    return rms_norm(
        residual_stream,
        parameters["final_normalization.normalization_scale"],
        configuration.rms_epsilon,
        context=execution.numeric,
        route=RmsTraceRoute(
            "final_normalization",
            f"{block_prefix(configuration.block_count - 1)}.next_residual_stream",
            execution.retain_activation_cache,
        ),
    )


def evaluate_forward(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    parameters: Mapping[str, FloatTensor],
    input_tensor: FloatTensor,
    request: ForwardEvaluationRequest,
) -> ForwardEvaluation:
    """Execute the graph while constructing reverse-only state exactly when requested."""
    prepared = _prepare_forward(
        configuration,
        workload_configuration,
        parameters,
        input_tensor,
        request,
    )
    return _evaluate_forward(configuration, prepared)


def _evaluate_forward(
    configuration: ModelConfiguration, prepared: _PreparedForward
) -> ForwardEvaluation:
    """Evaluate one already-admitted graph with its process-local numeric context."""
    context = prepared.execution.numeric
    recorder = context.recorder
    validated = prepared.parameters
    compute_input = prepared.input_tensor
    retain_activation_cache = prepared.execution.retain_activation_cache
    residual_stream = matrix_multiplication(
        compute_input,
        validated["input_projection.weight"],
        context,
        "input_projection",
        "input",
    )
    block_records: list[BlockActivationRecord] = []
    for block_number in range(configuration.block_count):
        residual_stream, block_record = _block_forward(
            configuration,
            validated,
            block_number,
            residual_stream,
            prepared.execution,
        )
        if block_record is not None:
            block_records.append(block_record)

    final_normalized, final_cache = _final_normalization(
        configuration, validated, residual_stream, prepared.execution
    )
    output = _output_forward(configuration, validated, final_normalized, context)
    require_finite(output, "output")
    numeric_trace = recorder.freeze() if recorder is not None else None
    if not retain_activation_cache:
        return ForwardEvaluation(output, numeric_trace, None)
    if final_cache is None or len(block_records) != configuration.block_count:
        raise AssertionError("cache-retaining forward omitted reverse-only state")
    lifecycle_authority = _ActivationCacheAuthority(
        parameter_fingerprint(validated), tolerance_profile=context.tolerance_profile
    )
    activation_record = seal_activation_record(
        configuration,
        prepared.workload,
        ActivationRecord(
            context.numeric_mode,
            recorder is not None,
            prepared.parameter_generation_id,
            prepared.configuration_sha256,
            prepared.batch_identity,
            immutable_float_tensor(compute_input),
            immutable_float_tensor(output),
            tuple(block_records),
            final_cache,
            immutable_float_tensor(final_normalized),
            lifecycle_authority,
            "",
        ),
    )
    return ForwardEvaluation(
        output,
        numeric_trace,
        ForwardResult(
            output,
            context.numeric_mode,
            recorder is not None,
            numeric_trace,
            activation_record,
            lifecycle_authority,
        ),
    )


def forward(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    parameters: Mapping[str, FloatTensor],
    input_tensor: FloatTensor,
    request: CachedForwardRequest,
) -> ForwardResult:
    """Return a mode-bound cached GRAPH-001 result without persisting an artifact."""

    if type(request) is not CachedForwardRequest:
        raise CanonicalReferenceError("request must be an exact CachedForwardRequest")
    batch_identity, configuration_sha256, numeric_request = _validate_forward_request_fields(
        request.batch_identity,
        request.configuration_sha256,
        request.numeric_request,
    )
    evaluation = evaluate_forward(
        configuration,
        workload_configuration,
        parameters,
        input_tensor,
        ForwardEvaluationRequest(
            batch_identity,
            configuration_sha256,
            numeric_request,
            True,
        ),
    )
    if evaluation.cached_result is None:
        raise AssertionError("cached forward did not return its retained result")
    return evaluation.cached_result
