"""Closed configuration-owned optimizer-state compatibility identity."""

import hashlib
import math
import re
from dataclasses import dataclass, replace
from typing import Any, Final, Literal, cast, final

import rfc8785

from .errors import ConfigurationError
from .model_identity import model_sha256
from .optimizer import OptimizerVariant, _is_muon_variant, _materialize_value
from .records import ConfigurationRecord, _revalidate_configuration_record

OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME: Final = "optimizer_state_compatibility_sha256"
OPTIMIZER_STATE_ALGORITHM_ID: Final = "adamw_with_cohort_products_v1"
OPTIMIZER_STATE_ENCODING_ID: Final = "optimizer_state_tensorpack_and_ledger_v1"
PARAMETER_ROLE_ASSIGNMENT_ID: Final = "residual_swiglu_mlp_parameter_roles_v1"
PARAMETER_COHORT_LAYOUT_ID: Final = "residual_swiglu_mlp_update_cohorts_v1"
BIAS_CORRECTION_FREEZE_RESET_SEMANTICS_ID: Final = "cohort_bias_correction_freeze_reset_v1"
MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT: Final = 707
MUON_OPTIMIZER_ALGORITHM_ID: Final = (
    "muon_exponential_moving_average_nesterov_newton_schulz_five_fp32_adamw_remainder_v1"
)
MUON_PARAMETER_ROLE_ASSIGNMENT_ID: Final = "residual_swiglu_mlp_muon_hybrid_parameter_roles_v1"
MUON_AGE_SEMANTICS_ID: Final = "muon_hybrid_cohort_products_freeze_reset_v1"

type OptimizerAlgorithmIdentity = Literal[
    "adamw_with_cohort_products_v1",
    "muon_exponential_moving_average_nesterov_newton_schulz_five_fp32_adamw_remainder_v1",
]
type OptimizerStateEncodingIdentity = Literal["optimizer_state_tensorpack_and_ledger_v1"]
type OptimizerStateCodecIdentity = Literal[
    "fp32_moment_tensors_v1",
    "dynamic_blockwise_q8_moment_tensors_v1",
    "muon_fp32_momentum_adamw_fp32_moments_v1",
    "muon_cohort_linear_q8_momentum_adamw_fp32_v1",
]

_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_FIELDS_IN_COMPARISON_ORDER: Final = (
    "projection_name",
    "model_sha256",
    "optimizer_algorithm_id",
    "optimizer_variant",
    "optimizer_state_encoding_id",
    "optimizer_state_codec_id",
    "parameter_role_assignment_id",
    "parameter_cohort_layout_id",
    "master_dtype",
    "beta_one",
    "beta_two",
    "bias_correction_freeze_reset_semantics_id",
)
_FIELDS: Final = frozenset(_FIELDS_IN_COMPARISON_ORDER)
_MUON_FIELDS_IN_COMPARISON_ORDER: Final = (
    *_FIELDS_IN_COMPARISON_ORDER[:-1],
    "momentum",
    _FIELDS_IN_COMPARISON_ORDER[-1],
)
_CODEC_BY_VARIANT: Final = {
    "adamw32": "fp32_moment_tensors_v1",
    "hybrid_blockwise_adamw8bit": "dynamic_blockwise_q8_moment_tensors_v1",
    "muon_hybrid32": "muon_fp32_momentum_adamw_fp32_moments_v1",
    "muon_hybrid_blockwise8bit": "muon_cohort_linear_q8_momentum_adamw_fp32_v1",
}


def optimizer_state_compatibility_limit(variant: OptimizerVariant) -> int:
    # contract: exact independently rederived per-variant maxima, not a widened AdamW cap.
    if variant == "muon_hybrid32":
        return 803
    if variant == "muon_hybrid_blockwise8bit":
        return 819
    return MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateCompatibility:
    """Persist the exact closed state-continuation projection in comparison order."""

    projection_name: str
    model_sha256: str
    optimizer_algorithm_id: OptimizerAlgorithmIdentity
    optimizer_variant: OptimizerVariant
    optimizer_state_encoding_id: OptimizerStateEncodingIdentity
    optimizer_state_codec_id: OptimizerStateCodecIdentity
    parameter_role_assignment_id: str
    parameter_cohort_layout_id: str
    master_dtype: str
    beta_one: float
    beta_two: float
    bias_correction_freeze_reset_semantics_id: str
    momentum: float | None = None

    def __post_init__(self) -> None:
        if self.projection_name != OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME:
            raise ConfigurationError("optimizer-state compatibility projection_name is unsupported")
        if type(self.model_sha256) is not str or _SHA256.fullmatch(self.model_sha256) is None:
            raise ConfigurationError("optimizer-state compatibility model_sha256 is invalid")
        muon = _is_muon_variant(self.optimizer_variant)
        expected_strings = (
            (
                self.optimizer_algorithm_id,
                MUON_OPTIMIZER_ALGORITHM_ID if muon else OPTIMIZER_STATE_ALGORITHM_ID,
                "algorithm",
            ),
            (self.optimizer_state_encoding_id, OPTIMIZER_STATE_ENCODING_ID, "encoding"),
            (
                self.parameter_role_assignment_id,
                MUON_PARAMETER_ROLE_ASSIGNMENT_ID if muon else PARAMETER_ROLE_ASSIGNMENT_ID,
                "parameter role assignment",
            ),
            (
                self.parameter_cohort_layout_id,
                PARAMETER_COHORT_LAYOUT_ID,
                "parameter cohort layout",
            ),
            (
                self.bias_correction_freeze_reset_semantics_id,
                MUON_AGE_SEMANTICS_ID if muon else BIAS_CORRECTION_FREEZE_RESET_SEMANTICS_ID,
                "bias-correction/freeze/reset semantics",
            ),
        )
        for observed, expected, role in expected_strings:
            if type(observed) is not str or observed != expected:
                raise ConfigurationError(f"optimizer-state compatibility {role} is unsupported")
        variant = cast(object, self.optimizer_variant)
        if type(variant) is not str or variant not in _CODEC_BY_VARIANT:
            raise ConfigurationError("optimizer-state compatibility variant is unsupported")
        if self.optimizer_state_codec_id != _CODEC_BY_VARIANT[self.optimizer_variant]:
            raise ConfigurationError("optimizer-state compatibility codec disagrees with variant")
        if type(self.master_dtype) is not str or self.master_dtype != "fp32":
            raise ConfigurationError("optimizer-state compatibility master_dtype must be fp32")
        beta_one = _materialize_value(value=self.beta_one, name="beta_one", domain="unit_interval")
        beta_two = _materialize_value(value=self.beta_two, name="beta_two", domain="unit_interval")
        object.__setattr__(self, "beta_one", beta_one)
        object.__setattr__(self, "beta_two", beta_two)
        if muon:
            object.__setattr__(
                self,
                "momentum",
                _materialize_value(value=self.momentum, name="momentum", domain="unit_interval"),
            )
        elif self.momentum is not None:
            raise ConfigurationError("AdamW compatibility has no momentum field")


def optimizer_state_compatibility_document(
    value: OptimizerStateCompatibility,
) -> dict[str, object]:
    """Project one exact typed value into its closed JSON object representation."""

    if type(value) is not OptimizerStateCompatibility:
        raise ConfigurationError("optimizer-state compatibility must use its exact type")
    try:
        value = replace(value)
    except AttributeError as error:
        raise ConfigurationError("optimizer-state compatibility must be complete") from error
    fields = (
        _MUON_FIELDS_IN_COMPARISON_ORDER
        if _is_muon_variant(value.optimizer_variant)
        else _FIELDS_IN_COMPARISON_ORDER
    )
    return {name: getattr(value, name) for name in fields}


def optimizer_state_compatibility_bytes(value: OptimizerStateCompatibility) -> bytes:
    """Encode the exact named projection as bounded RFC 8785 bytes."""

    if type(value) is not OptimizerStateCompatibility:
        raise ConfigurationError("optimizer-state compatibility must use its exact type")
    try:
        payload = rfc8785.dumps(cast(Any, optimizer_state_compatibility_document(value)))
    except rfc8785.CanonicalizationError as error:
        raise ConfigurationError(
            "optimizer-state compatibility cannot be represented as RFC 8785 JSON"
        ) from error
    if len(payload) > optimizer_state_compatibility_limit(value.optimizer_variant):
        raise ConfigurationError("optimizer-state compatibility exceeds its exact byte limit")
    return payload


def optimizer_state_compatibility_sha256(value: OptimizerStateCompatibility) -> str:
    """Hash the exact closed state-continuation projection."""

    return hashlib.sha256(optimizer_state_compatibility_bytes(value)).hexdigest()


def derive_optimizer_state_compatibility(
    configuration: ConfigurationRecord,
) -> OptimizerStateCompatibility:
    """Independently derive the complete projection from an admitted target configuration."""

    snapshot = _revalidate_configuration_record(configuration)
    optimizer = snapshot.optimizer_configuration
    if optimizer is None:
        raise ConfigurationError("optimizer-state compatibility requires optimizer configuration")
    variant = optimizer.optimizer_variant
    muon = _is_muon_variant(variant)
    return OptimizerStateCompatibility(
        projection_name=OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME,
        model_sha256=model_sha256(snapshot.model_configuration),
        optimizer_algorithm_id=MUON_OPTIMIZER_ALGORITHM_ID
        if muon
        else OPTIMIZER_STATE_ALGORITHM_ID,
        optimizer_variant=variant,
        optimizer_state_encoding_id=OPTIMIZER_STATE_ENCODING_ID,
        optimizer_state_codec_id=cast(OptimizerStateCodecIdentity, _CODEC_BY_VARIANT[variant]),
        parameter_role_assignment_id=MUON_PARAMETER_ROLE_ASSIGNMENT_ID
        if muon
        else PARAMETER_ROLE_ASSIGNMENT_ID,
        parameter_cohort_layout_id=PARAMETER_COHORT_LAYOUT_ID,
        master_dtype=snapshot.execution_configuration.master_dtype,
        beta_one=optimizer.beta_one,
        beta_two=optimizer.beta_two,
        bias_correction_freeze_reset_semantics_id=MUON_AGE_SEMANTICS_ID
        if muon
        else BIAS_CORRECTION_FREEZE_RESET_SEMANTICS_ID,
        momentum=optimizer.momentum if muon else None,
    )


def _json_beta(value: object, role: str) -> float:
    if type(value) not in (int, float):
        raise ConfigurationError(f"optimizer-state compatibility {role} must be a JSON number")
    result = float(cast(int | float, value))
    if not math.isfinite(result):
        raise ConfigurationError(f"optimizer-state compatibility {role} must be finite")
    return result


def optimizer_state_compatibility_from_document(
    value: object,
) -> OptimizerStateCompatibility:
    """Strictly decode one already parsed closed projection object."""

    if type(value) is not dict:
        raise ConfigurationError("optimizer-state compatibility must be a closed object")
    muon = value.get("optimizer_variant") in ("muon_hybrid32", "muon_hybrid_blockwise8bit")
    fields = frozenset(_MUON_FIELDS_IN_COMPARISON_ORDER) if muon else _FIELDS
    if frozenset(value) != fields:
        raise ConfigurationError("optimizer-state compatibility fields are incomplete or unknown")
    document = cast(dict[str, object], value)
    return OptimizerStateCompatibility(
        projection_name=cast(str, document["projection_name"]),
        model_sha256=cast(str, document["model_sha256"]),
        optimizer_algorithm_id=cast(OptimizerAlgorithmIdentity, document["optimizer_algorithm_id"]),
        optimizer_variant=cast(OptimizerVariant, document["optimizer_variant"]),
        optimizer_state_encoding_id=cast(
            OptimizerStateEncodingIdentity, document["optimizer_state_encoding_id"]
        ),
        optimizer_state_codec_id=cast(
            OptimizerStateCodecIdentity, document["optimizer_state_codec_id"]
        ),
        parameter_role_assignment_id=cast(str, document["parameter_role_assignment_id"]),
        parameter_cohort_layout_id=cast(str, document["parameter_cohort_layout_id"]),
        master_dtype=cast(str, document["master_dtype"]),
        beta_one=_json_beta(document["beta_one"], "beta_one"),
        beta_two=_json_beta(document["beta_two"], "beta_two"),
        bias_correction_freeze_reset_semantics_id=cast(
            str, document["bias_correction_freeze_reset_semantics_id"]
        ),
        momentum=_json_beta(document["momentum"], "momentum") if muon else None,
    )


def first_optimizer_state_compatibility_difference(
    persisted: OptimizerStateCompatibility,
    live: OptimizerStateCompatibility,
) -> str | None:
    """Name the first unequal field in the one protected comparison order."""

    if (
        type(persisted) is not OptimizerStateCompatibility
        or type(live) is not OptimizerStateCompatibility
    ):
        raise ConfigurationError("compatibility comparison requires exact projection values")
    persisted = replace(persisted)
    live = replace(live)
    fields = (
        _MUON_FIELDS_IN_COMPARISON_ORDER
        if _is_muon_variant(persisted.optimizer_variant) or _is_muon_variant(live.optimizer_variant)
        else _FIELDS_IN_COMPARISON_ORDER
    )
    for name in fields:
        if getattr(persisted, name) != getattr(live, name):
            return name
    return None


__all__ = [
    "MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT",
    "OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME",
    "OptimizerStateCompatibility",
    "derive_optimizer_state_compatibility",
    "first_optimizer_state_compatibility_difference",
    "optimizer_state_compatibility_bytes",
    "optimizer_state_compatibility_document",
    "optimizer_state_compatibility_from_document",
    "optimizer_state_compatibility_sha256",
    "require_optimizer_state_compatibility",
]


def require_optimizer_state_compatibility(
    persisted: OptimizerStateCompatibility, live: OptimizerStateCompatibility
) -> None:
    """Refuse the first unequal persisted field, without deciding an engine's state adoption."""

    difference = first_optimizer_state_compatibility_difference(persisted, live)
    if difference is not None:
        raise ValueError(f"optimizer state compatibility differs at {difference}")
