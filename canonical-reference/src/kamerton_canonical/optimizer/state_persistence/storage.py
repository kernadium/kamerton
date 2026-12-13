"""Variant-tagged moment storage for the canonical OPT-STATE-001 optimizers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import final

import numpy as np

from ...configuration import OptimizerVariant
from ...configuration.optimizer import _is_muon_variant
from ...data_type import DataTypeError, FloatTensor, require_finite, require_tensor
from ..cohorts import (
    OptimizerCohortLayout,
    cohort_count,
    optimizer_cohort_layout,
    parameter_cohort_activity,
)
from ..muon.blocks import is_muon_parameter
from ..muon.payload import MuonHybridPayload
from ..muon.storage import authenticate_muon_payload, store_muon_payload
from ..ports import (
    OptimizerError,
    OptimizerParameterMetadata,
    OptimizerParameterPlan,
    OptimizerParameterSpec,
    _mapping_names_match_specifications,
    optimizer_parameter_specifications,
)
from .codec import (
    BlockwiseMomentEncoding,
    _encode_updated_q8_moment,
    decode_moment,
    encode_first_moment,
    encode_second_moment,
    optimizer_storage_eligibility,
)

type StoredMoment = FloatTensor | BlockwiseMomentEncoding


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class AdamW32Payload:
    """Store both moments as fp32 tensors for every canonical parameter."""

    first_moment: Mapping[str, FloatTensor]
    second_moment: Mapping[str, FloatTensor]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class HybridBlockwiseAdamW8bitPayload:
    """Store eligible matrix moments as q8 and every other moment as fp32."""

    first_moment: Mapping[str, StoredMoment]
    second_moment: Mapping[str, StoredMoment]


type OptimizerPayload = AdamW32Payload | HybridBlockwiseAdamW8bitPayload | MuonHybridPayload


@final
@dataclass(frozen=True, slots=True)
class _AuthenticatedOptimizerPayload:
    """Hold one owned stored snapshot and its corresponding logical moments."""

    stored_payload: OptimizerPayload
    first_moment: Mapping[str, FloatTensor]
    second_moment: Mapping[str, FloatTensor]


def readonly_tensor(tensor: FloatTensor) -> FloatTensor:
    """Return a nonaliasing immutable fp32 tensor with the same logical shape."""

    return np.frombuffer(tensor.tobytes(order="C"), dtype=np.float32).reshape(tensor.shape)


def readonly_registry(registry: Mapping[str, FloatTensor]) -> Mapping[str, FloatTensor]:
    """Own an ordered registry and all of its fp32 tensor bytes."""

    return MappingProxyType({name: readonly_tensor(tensor) for name, tensor in registry.items()})


def _require_mapping_names(
    specifications: Sequence[OptimizerParameterSpec],
    mapping: Mapping[str, StoredMoment],
    role: str,
) -> None:
    if not isinstance(mapping, Mapping) or not _mapping_names_match_specifications(
        mapping, specifications
    ):
        raise OptimizerError(f"{role} parameter names or order do not match the registry")


def _require_fp32_moment(
    value: StoredMoment, spec: OptimizerParameterMetadata, *, role: str, second: bool
) -> FloatTensor:
    if not isinstance(value, np.ndarray):
        raise OptimizerError(f"{role} must use fp32 storage")
    try:
        tensor = require_tensor(value, np.float32, spec.shape, role)
        snapshot = readonly_tensor(tensor)
        require_finite(snapshot, role)
    except DataTypeError as error:
        raise OptimizerError(str(error)) from error
    if second and bool((snapshot < np.float32(0.0)).any()):
        raise OptimizerError("second_moment entries must be nonnegative")
    return snapshot


def _require_q8_moment(
    value: StoredMoment, spec: OptimizerParameterMetadata, *, role: str, second: bool
) -> tuple[BlockwiseMomentEncoding, FloatTensor]:
    if type(value) is not BlockwiseMomentEncoding:
        raise OptimizerError(f"{role} must use canonical q8 storage")
    encoding = BlockwiseMomentEncoding(
        kind=value.kind,
        moment_code=value.moment_code,
        moment_scale=value.moment_scale,
    )
    expected_kind = "unsigned_second_moment" if second else "signed_first_moment"
    if encoding.kind != expected_kind:
        raise OptimizerError(f"{role} has the wrong q8 moment kind")
    if encoding.moment_code.shape != spec.shape:
        raise OptimizerError(f"{role} q8 code shape does not match the parameter")
    decoded = decode_moment(encoding)
    try:
        require_finite(decoded, role)
    except DataTypeError as error:
        raise OptimizerError(str(error)) from error
    return encoding, decoded


def _authenticated_mapping(
    *,
    specifications: Sequence[OptimizerParameterSpec],
    mapping: Mapping[str, StoredMoment],
    role: str,
    second: bool,
    hybrid: bool,
) -> tuple[Mapping[str, StoredMoment], Mapping[str, FloatTensor]]:
    _require_mapping_names(specifications, mapping, role)
    stored: dict[str, StoredMoment] = {}
    logical: dict[str, FloatTensor] = {}
    variant: OptimizerVariant = "hybrid_blockwise_adamw8bit" if hybrid else "adamw32"
    for spec in specifications:
        value = mapping[spec.name]
        if optimizer_storage_eligibility(variant, spec) == "blockwise_q8_moment":
            encoding, decoded = _require_q8_moment(
                value, spec, role=f"{spec.name}.{role}", second=second
            )
            stored[spec.name] = encoding
            logical[spec.name] = decoded
        else:
            snapshot = _require_fp32_moment(value, spec, role=f"{spec.name}.{role}", second=second)
            stored[spec.name] = snapshot
            logical[spec.name] = snapshot
    return MappingProxyType(stored), MappingProxyType(logical)


def authenticate_optimizer_payload(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_variant: OptimizerVariant,
    payload: OptimizerPayload,
) -> _AuthenticatedOptimizerPayload:
    """Capture and validate one complete payload before any consumer observes its values."""

    if _is_muon_variant(optimizer_variant):
        if type(payload) is not MuonHybridPayload:
            raise OptimizerError("Muon state must use its MuonHybridPayload")
        stored, logical_first, logical_second = authenticate_muon_payload(
            parameter_plan, optimizer_variant, payload
        )
        return _AuthenticatedOptimizerPayload(
            stored_payload=stored, first_moment=logical_first, second_moment=logical_second
        )
    if optimizer_variant == "adamw32":
        if type(payload) is not AdamW32Payload:
            raise OptimizerError("adamw32 state must use an AdamW32Payload")
        first: Mapping[str, StoredMoment] = payload.first_moment
        second: Mapping[str, StoredMoment] = payload.second_moment
        hybrid = False
    elif optimizer_variant == "hybrid_blockwise_adamw8bit":
        if type(payload) is not HybridBlockwiseAdamW8bitPayload:
            raise OptimizerError("hybrid_blockwise_adamw8bit state must use its Hybrid payload")
        first = payload.first_moment
        second = payload.second_moment
        hybrid = True
    else:
        raise OptimizerError("optimizer_variant is outside OPT-STATE-001")
    specifications = optimizer_parameter_specifications(parameter_plan)
    stored_first, logical_first = _authenticated_mapping(
        specifications=specifications,
        mapping=first,
        role="first_moment",
        second=False,
        hybrid=hybrid,
    )
    stored_second, logical_second = _authenticated_mapping(
        specifications=specifications,
        mapping=second,
        role="second_moment",
        second=True,
        hybrid=hybrid,
    )
    stored_payload: OptimizerPayload
    if optimizer_variant == "adamw32":
        stored_payload = AdamW32Payload(
            first_moment=logical_first,
            second_moment=logical_second,
        )
    else:
        stored_payload = HybridBlockwiseAdamW8bitPayload(
            first_moment=stored_first,
            second_moment=stored_second,
        )
    return _AuthenticatedOptimizerPayload(
        stored_payload=stored_payload,
        first_moment=logical_first,
        second_moment=logical_second,
    )


def validate_and_decode_payload(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_variant: OptimizerVariant,
    payload: OptimizerPayload,
) -> tuple[dict[str, FloatTensor], dict[str, FloatTensor]]:
    """Validate a complete tagged payload and return its fp32 logical moments."""

    authenticated = authenticate_optimizer_payload(
        parameter_plan=parameter_plan,
        optimizer_variant=optimizer_variant,
        payload=payload,
    )
    return dict(authenticated.first_moment), dict(authenticated.second_moment)


def _stored_hybrid_mapping(
    *,
    specifications: Sequence[OptimizerParameterSpec],
    logical: Mapping[str, FloatTensor],
    second: bool,
) -> Mapping[str, StoredMoment]:
    stored: dict[str, StoredMoment] = {}
    for spec in specifications:
        tensor = logical[spec.name]
        if (
            optimizer_storage_eligibility("hybrid_blockwise_adamw8bit", spec)
            == "blockwise_q8_moment"
        ):
            stored[spec.name] = (
                encode_second_moment(tensor) if second else encode_first_moment(tensor)
            )
        else:
            stored[spec.name] = readonly_tensor(tensor)
    return MappingProxyType(stored)


def _stored_updated_hybrid_mapping(
    *,
    specifications: Sequence[OptimizerParameterSpec],
    logical_and_previous: tuple[Mapping[str, FloatTensor], Mapping[str, StoredMoment]],
    cohort_layout: OptimizerCohortLayout,
    frozen_cohorts: frozenset[int],
    second: bool,
) -> Mapping[str, StoredMoment]:
    logical, previous = logical_and_previous
    stored: dict[str, StoredMoment] = {}
    for spec in specifications:
        tensor = logical[spec.name]
        if (
            optimizer_storage_eligibility("hybrid_blockwise_adamw8bit", spec)
            == "blockwise_q8_moment"
        ):
            previous_encoding = previous[spec.name]
            if type(previous_encoding) is not BlockwiseMomentEncoding:
                raise OptimizerError("authenticated hybrid state lost its q8 encoding")
            _, active = parameter_cohort_activity(cohort_layout, spec, tensor, frozen_cohorts)
            stored[spec.name] = _encode_updated_q8_moment(
                logical=tensor,
                previous=previous_encoding,
                active=active,
                second=second,
            )
        else:
            stored[spec.name] = readonly_tensor(tensor)
    return MappingProxyType(stored)


def store_payload(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_variant: OptimizerVariant,
    first_moment: Mapping[str, FloatTensor],
    second_moment: Mapping[str, FloatTensor],
) -> OptimizerPayload:
    """Validate unquantized moments, then own them in the selected between-step format."""

    if _is_muon_variant(optimizer_variant):
        return store_muon_payload(parameter_plan, optimizer_variant, (first_moment, second_moment))
    specifications = optimizer_parameter_specifications(parameter_plan)
    _, logical_first = _authenticated_mapping(
        specifications=specifications,
        mapping=first_moment,
        role="first_moment",
        second=False,
        hybrid=False,
    )
    _, logical_second = _authenticated_mapping(
        specifications=specifications,
        mapping=second_moment,
        role="second_moment",
        second=True,
        hybrid=False,
    )
    if optimizer_variant == "adamw32":
        return AdamW32Payload(
            first_moment=readonly_registry(logical_first),
            second_moment=readonly_registry(logical_second),
        )
    if optimizer_variant == "hybrid_blockwise_adamw8bit":
        return HybridBlockwiseAdamW8bitPayload(
            first_moment=_stored_hybrid_mapping(
                specifications=specifications, logical=logical_first, second=False
            ),
            second_moment=_stored_hybrid_mapping(
                specifications=specifications, logical=logical_second, second=True
            ),
        )
    raise OptimizerError("optimizer_variant is outside OPT-STATE-001")


def store_updated_payload(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_variant: OptimizerVariant,
    logical_moments: tuple[Mapping[str, FloatTensor], Mapping[str, FloatTensor]],
    previous_payload: OptimizerPayload,
    frozen_cohorts: frozenset[int],
) -> OptimizerPayload:
    """Store one masked transaction without rewriting q8 blocks outside its active cohorts."""

    if _is_muon_variant(optimizer_variant):
        if type(previous_payload) is not MuonHybridPayload:
            raise OptimizerError("Muon state lost its tagged payload")
        return store_muon_payload(
            parameter_plan,
            optimizer_variant,
            logical_moments,
            previous=previous_payload,
            frozen_cohorts=frozen_cohorts,
        )
    first_moment, second_moment = logical_moments
    if optimizer_variant != "hybrid_blockwise_adamw8bit" or not frozen_cohorts:
        return store_payload(
            parameter_plan=parameter_plan,
            optimizer_variant=optimizer_variant,
            first_moment=first_moment,
            second_moment=second_moment,
        )
    if type(previous_payload) is not HybridBlockwiseAdamW8bitPayload:
        raise OptimizerError("authenticated hybrid state lost its tagged payload")
    specifications = optimizer_parameter_specifications(parameter_plan)
    _, logical_first = _authenticated_mapping(
        specifications=specifications,
        mapping=first_moment,
        role="first_moment",
        second=False,
        hybrid=False,
    )
    _, logical_second = _authenticated_mapping(
        specifications=specifications,
        mapping=second_moment,
        role="second_moment",
        second=True,
        hybrid=False,
    )
    cohort_layout = optimizer_cohort_layout(parameter_plan)
    return HybridBlockwiseAdamW8bitPayload(
        first_moment=_stored_updated_hybrid_mapping(
            specifications=specifications,
            logical_and_previous=(logical_first, previous_payload.first_moment),
            cohort_layout=cohort_layout,
            frozen_cohorts=frozen_cohorts,
            second=False,
        ),
        second_moment=_stored_updated_hybrid_mapping(
            specifications=specifications,
            logical_and_previous=(logical_second, previous_payload.second_moment),
            cohort_layout=cohort_layout,
            frozen_cohorts=frozen_cohorts,
            second=True,
        ),
    )


def store_reset_payload(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_variant: OptimizerVariant,
    logical_moments: tuple[Mapping[str, FloatTensor], Mapping[str, FloatTensor]],
    previous_payload: OptimizerPayload,
    selected_cohorts: frozenset[int],
) -> OptimizerPayload:
    """Re-encode exactly q8 blocks intersecting authenticated reset cohorts."""

    count = cohort_count(parameter_plan)
    if (
        type(selected_cohorts) is not frozenset
        or not selected_cohorts
        or any(type(value) is not int or not 0 <= value < count for value in selected_cohorts)
    ):
        raise OptimizerError("reset cohorts must be a nonempty in-range integer set")
    return store_updated_payload(
        parameter_plan=parameter_plan,
        optimizer_variant=optimizer_variant,
        logical_moments=logical_moments,
        previous_payload=previous_payload,
        frozen_cohorts=frozenset(range(count)).difference(selected_cohorts),
    )


def create_fresh_payload(
    parameter_plan: OptimizerParameterPlan,
    optimizer_variant: OptimizerVariant,
) -> OptimizerPayload:
    """Create exact logical positive-zero moments in the selected storage variant."""

    specifications = optimizer_parameter_specifications(parameter_plan)
    zero_moments = {spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in specifications}
    if _is_muon_variant(optimizer_variant):
        remainder = {
            spec.name: zero_moments[spec.name]
            for spec in specifications
            if not is_muon_parameter(spec)
        }
        return store_muon_payload(parameter_plan, optimizer_variant, (zero_moments, remainder))
    return store_payload(
        parameter_plan=parameter_plan,
        optimizer_variant=optimizer_variant,
        first_moment=zero_moments,
        second_moment=zero_moments,
    )
