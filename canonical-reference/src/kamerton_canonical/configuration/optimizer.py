"""Closed OPT-STATE-001 optimizer configuration values."""

import math
import struct
from dataclasses import dataclass
from typing import Literal, assert_never, final

from .errors import OptimizerConfigurationError

type OptimizerVariant = Literal[
    "adamw32", "hybrid_blockwise_adamw8bit", "muon_hybrid32", "muon_hybrid_blockwise8bit"
]
type _ConfigurationDomain = Literal["positive", "unit_interval", "nonnegative"]

_POSITIVE_ZERO = 0.0
_ONE = 1.0


def _require_optimizer_variant(value: object) -> None:
    if type(value) is not str or value not in (
        "adamw32",
        "hybrid_blockwise_adamw8bit",
        "muon_hybrid32",
        "muon_hybrid_blockwise8bit",
    ):
        raise OptimizerConfigurationError("optimizer_variant is outside OPT-STATE-001")


def round_binary32_scalar(
    value: float | int,
    *,
    role: str,
    error_type: type[Exception] = OptimizerConfigurationError,
) -> float:
    """Round one scalar to finite IEEE-754 binary32 or raise the caller's error type."""
    try:
        rounded = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, TypeError, ValueError, struct.error) as error:
        raise error_type(f"{role} does not fit finite binary32") from error
    if not math.isfinite(rounded):
        raise error_type(f"{role} must be finite binary32")
    return float(rounded)


def _round_binary32(value: float | int, *, role: str) -> float:
    return round_binary32_scalar(value, role=role)


def _materialize_value(*, value: float | None, name: str, domain: _ConfigurationDomain) -> float:
    if type(value) is not float:
        raise OptimizerConfigurationError(f"{name} must be an exact finite float")
    rounded = _round_binary32(value, role=name)
    negative_zero = rounded == _POSITIVE_ZERO and math.copysign(_ONE, rounded) < _POSITIVE_ZERO
    if negative_zero:
        raise OptimizerConfigurationError(f"{name} must not be negative zero")
    match domain:
        case "positive" if rounded <= _POSITIVE_ZERO:
            raise OptimizerConfigurationError(f"{name} must be greater than positive zero")
        case "unit_interval" if not _POSITIVE_ZERO <= rounded < _ONE:
            raise OptimizerConfigurationError(f"{name} must be in [0,1)")
        case "nonnegative" if rounded < _POSITIVE_ZERO:
            raise OptimizerConfigurationError(f"{name} must be nonnegative")
        case "positive" | "unit_interval" | "nonnegative":
            return rounded
    assert_never(domain)


def _is_muon_variant(value: OptimizerVariant) -> bool:
    return value in ("muon_hybrid32", "muon_hybrid_blockwise8bit")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerVariantPayload:
    """Represent the required empty closed OPT-STATE-001 configuration payload."""


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerConfiguration:
    """Represent materialized, validated OPT-STATE-001 configuration values."""

    optimizer_variant: OptimizerVariant
    learning_rate: float
    beta_one: float
    beta_two: float
    optimizer_epsilon: float
    weight_decay: float
    variant_payload: OptimizerVariantPayload
    # No numerical default: absent for AdamW, mandatory and validated for Muon.
    momentum: float | None = None

    def __post_init__(self) -> None:
        _require_optimizer_variant(self.optimizer_variant)
        if _is_muon_variant(self.optimizer_variant):
            momentum = _materialize_value(
                value=self.momentum, name="momentum", domain="unit_interval"
            )
            object.__setattr__(self, "momentum", momentum)
        elif self.momentum is not None:
            raise OptimizerConfigurationError("momentum is not a field of an AdamW configuration")
        if type(self.variant_payload) is not OptimizerVariantPayload:
            raise OptimizerConfigurationError(
                "variant_payload must be the empty closed optimizer record"
            )
        learning_rate = _materialize_value(
            value=self.learning_rate, name="learning_rate", domain="positive"
        )
        beta_one = _materialize_value(value=self.beta_one, name="beta_one", domain="unit_interval")
        beta_two = _materialize_value(value=self.beta_two, name="beta_two", domain="unit_interval")
        optimizer_epsilon = _materialize_value(
            value=self.optimizer_epsilon, name="optimizer_epsilon", domain="positive"
        )
        weight_decay = _materialize_value(
            value=self.weight_decay, name="weight_decay", domain="nonnegative"
        )
        decay_fraction = _round_binary32(
            learning_rate * weight_decay, role="learning_rate times weight_decay"
        )
        if decay_fraction >= _ONE:
            raise OptimizerConfigurationError(
                "learning_rate times weight_decay must be less than one"
            )
        object.__setattr__(self, "learning_rate", learning_rate)
        object.__setattr__(self, "beta_one", beta_one)
        object.__setattr__(self, "beta_two", beta_two)
        object.__setattr__(self, "optimizer_epsilon", optimizer_epsilon)
        object.__setattr__(self, "weight_decay", weight_decay)


def _revalidate_optimizer_configuration(value: object) -> OptimizerConfiguration:
    """Return a fresh validated snapshot of one exact current optimizer value."""

    if type(value) is not OptimizerConfiguration:
        raise OptimizerConfigurationError(
            "optimizer_configuration must be an exact OptimizerConfiguration"
        )
    candidate = value
    try:
        return OptimizerConfiguration(
            optimizer_variant=candidate.optimizer_variant,
            learning_rate=candidate.learning_rate,
            beta_one=candidate.beta_one,
            beta_two=candidate.beta_two,
            optimizer_epsilon=candidate.optimizer_epsilon,
            weight_decay=candidate.weight_decay,
            variant_payload=candidate.variant_payload,
            momentum=candidate.momentum,
        )
    except AttributeError as error:
        raise OptimizerConfigurationError(
            "optimizer_configuration is an incomplete forged exact-type value"
        ) from error


__all__ = [
    "OptimizerConfiguration",
    "OptimizerVariant",
    "OptimizerVariantPayload",
]
