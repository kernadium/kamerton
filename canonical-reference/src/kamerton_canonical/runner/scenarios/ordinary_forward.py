"""Authenticated native composition of the four PROTOCOL-001 forward result shapes."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict, Unpack, final

import numpy as np

from ...configuration import (
    ConfigurationRecord,
    configuration_sha256,
    parse_configuration,
    validate_configuration,
)
from ...data_type import FloatTensor, NumericMode, Target
from ...engine.inference import (
    ForwardEvaluation,
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    ForwardResult,
    evaluate_forward,
)
from ...errors import CanonicalReferenceError
from ...kernels import loss_value


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OrdinaryForwardResult:
    """Carry output and the two independently optional ordinary forward results."""

    output: FloatTensor
    loss: np.float32 | None
    activation_cache: ForwardResult | None


class _OrdinaryForwardArguments(TypedDict):
    configuration_payload: bytes
    configuration_byte_count: int
    configuration_digest: str
    parameter_registry: Mapping[str, FloatTensor]
    input_tensor: FloatTensor
    target: Target | None
    batch_identity: str
    retain_activation_cache: bool


def _configuration(
    payload: bytes,
    byte_count: int,
    digest: str,
) -> tuple[ConfigurationRecord, str]:
    parsed = parse_configuration(
        payload,
        expected_byte_count=byte_count,
        expected_sha256=digest,
    )
    configuration = validate_configuration(parsed)
    if configuration_sha256(payload) != digest:
        raise AssertionError("configuration parser returned an unauthenticated payload")
    return configuration, digest


def _numeric_mode(configuration: object) -> NumericMode:
    if type(configuration) is not ConfigurationRecord:
        raise AssertionError("validated configuration lost its exact record type")
    execution = configuration.execution_configuration
    if (
        execution.compute_dtype != execution.storage_dtype
        or execution.storage_dtype not in ("bf16", "fp32")
        or execution.accumulation_dtype != "fp64"
    ):
        raise CanonicalReferenceError(
            "canonical ordinary forward requires matching bf16/fp32 compute and storage "
            "with fp64 reference accumulation"
        )
    return execution.storage_dtype


def execute_ordinary_forward(
    **arguments: Unpack[_OrdinaryForwardArguments],
) -> OrdinaryForwardResult:
    """Execute output plus independently selected loss and native backward cache."""

    if frozenset(arguments) != frozenset(_OrdinaryForwardArguments.__required_keys__):
        raise CanonicalReferenceError("ordinary forward arguments are incomplete or unknown")
    parameter_registry = arguments["parameter_registry"]
    input_tensor = arguments["input_tensor"]
    target = arguments["target"]
    batch_identity = arguments["batch_identity"]
    retain_activation_cache = arguments["retain_activation_cache"]
    configuration_value, checked_digest = _configuration(
        arguments["configuration_payload"],
        arguments["configuration_byte_count"],
        arguments["configuration_digest"],
    )
    configuration = configuration_value
    if type(configuration) is not ConfigurationRecord:
        raise AssertionError("validated configuration lost its exact record type")
    workload = configuration.workload_configuration
    if workload is None:
        raise CanonicalReferenceError("ordinary forward requires workload_configuration")
    loss_requested = workload.loss_identity is not None
    if (target is not None) != loss_requested:
        raise CanonicalReferenceError(
            "forward target presence must match the configured nonnull loss_identity"
        )
    if type(retain_activation_cache) is not bool:
        raise CanonicalReferenceError("retain_activation_cache must be a boolean")
    mode = _numeric_mode(configuration)
    evaluation: ForwardEvaluation = evaluate_forward(
        configuration.model_configuration,
        workload,
        parameter_registry,
        input_tensor,
        ForwardEvaluationRequest(
            batch_identity,
            checked_digest,
            ForwardNumericRequest(mode, False),
            retain_activation_cache,
        ),
    )
    loss = (
        None
        if target is None
        else loss_value(
            configuration.model_configuration,
            workload,
            evaluation.output,
            target,
            mode,
        )
    )
    return OrdinaryForwardResult(
        output=evaluation.output,
        loss=loss,
        activation_cache=evaluation.cached_result,
    )


__all__ = ["OrdinaryForwardResult", "execute_ordinary_forward"]
