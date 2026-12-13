"""Authenticate and store exact Muon/remainder partitions without persistent shadows."""

from collections.abc import Mapping, Sequence
from types import MappingProxyType

import numpy as np

from ...configuration import OptimizerVariant
from ...data_type import (
    DataTypeError,
    FloatTensor,
    immutable_float_tensor,
    require_finite,
    require_tensor,
)
from ..cohorts import optimizer_cohort_layout, parameter_cohort_activity
from ..ports import (
    OptimizerError,
    OptimizerParameterPlan,
    OptimizerParameterSpec,
    _bounded_ordered_mapping_names,
    optimizer_parameter_specifications,
)
from .blocks import is_muon_parameter
from .codec import (
    MuonMomentumEncoding,
    authenticate_muon_momentum,
    decode_muon_momentum,
    encode_muon_momentum,
)
from .payload import MuonHybridPayload, StoredMuonMomentum


def _names(
    mapping: Mapping[str, object], specifications: Sequence[OptimizerParameterSpec], role: str
) -> None:
    expected = tuple(specification.name for specification in specifications)
    if (
        not isinstance(mapping, Mapping)
        or _bounded_ordered_mapping_names(mapping, len(expected)) != expected
    ):
        raise OptimizerError(f"{role} names or order disagree with its exact parameter partition")


def _moment(value: object, spec: OptimizerParameterSpec, *, second: bool = False) -> FloatTensor:
    if not isinstance(value, np.ndarray):
        raise OptimizerError(f"{spec.name} moment must use fp32 tensor storage")
    try:
        tensor = require_tensor(value, np.float32, spec.shape, spec.name)
        captured = immutable_float_tensor(tensor)
        require_finite(captured, spec.name)
    except DataTypeError as error:
        raise OptimizerError(str(error)) from error
    if second and bool((captured < np.float32(0.0)).any()):
        raise OptimizerError("AdamW remainder second_moment must be nonnegative")
    return captured


def authenticate_muon_payload(
    plan: OptimizerParameterPlan,
    variant: OptimizerVariant,
    payload: MuonHybridPayload,
) -> tuple[MuonHybridPayload, Mapping[str, FloatTensor], Mapping[str, FloatTensor]]:
    """Return immutable stored bytes and temporary decoded update operands only."""
    if variant not in ("muon_hybrid32", "muon_hybrid_blockwise8bit"):
        raise OptimizerError("Muon payload requires an exact Muon optimizer variant")
    if type(payload) is not MuonHybridPayload:
        raise OptimizerError("Muon state must use its exact MuonHybridPayload")
    try:
        payload = MuonHybridPayload(
            muon_momentum=payload.muon_momentum,
            first_moment=payload.first_moment,
            second_moment=payload.second_moment,
        )
    except AttributeError as error:
        raise OptimizerError("Muon payload must be a complete record") from error
    specs = optimizer_parameter_specifications(plan)
    matrices = tuple(spec for spec in specs if is_muon_parameter(spec))
    remainder = tuple(spec for spec in specs if not is_muon_parameter(spec))
    _names(payload.muon_momentum, matrices, "muon_momentum")
    _names(payload.first_moment, remainder, "first_moment")
    _names(payload.second_moment, remainder, "second_moment")
    momentum: dict[str, StoredMuonMomentum] = {}
    logical: dict[str, FloatTensor] = {}
    first: dict[str, FloatTensor] = {}
    second: dict[str, FloatTensor] = {}
    for spec in specs:
        if not is_muon_parameter(spec):
            first[spec.name] = _moment(payload.first_moment[spec.name], spec)
            logical[spec.name] = first[spec.name]
            second[spec.name] = _moment(payload.second_moment[spec.name], spec, second=True)
        elif variant == "muon_hybrid32":
            captured = _moment(payload.muon_momentum[spec.name], spec)
            momentum[spec.name] = captured
            logical[spec.name] = captured
        else:
            captured_encoding = authenticate_muon_momentum(payload.muon_momentum[spec.name])
            if (
                captured_encoding.parameter_role != spec.graph_role
                or captured_encoding.moment_code.shape != spec.shape
            ):
                raise OptimizerError(
                    "Muon stored momentum role or shape disagrees with its parameter"
                )
            momentum[spec.name] = captured_encoding
            logical[spec.name] = decode_muon_momentum(captured_encoding)
    stored = MuonHybridPayload(
        muon_momentum=MappingProxyType(momentum),
        first_moment=MappingProxyType(first),
        second_moment=MappingProxyType(second),
    )
    return stored, MappingProxyType(logical), MappingProxyType(second)


def store_muon_payload(
    plan: OptimizerParameterPlan,
    variant: OptimizerVariant,
    logical: tuple[Mapping[str, FloatTensor], Mapping[str, FloatTensor]],
    *,
    previous: MuonHybridPayload | None = None,
    frozen_cohorts: frozenset[int] = frozenset(),
) -> MuonHybridPayload:
    """Store no hidden FP32 momentum after a q8 transaction; retain frozen bytes."""
    if variant not in ("muon_hybrid32", "muon_hybrid_blockwise8bit"):
        raise OptimizerError("Muon payload requires an exact Muon optimizer variant")
    specs = optimizer_parameter_specifications(plan)
    remainder = tuple(spec for spec in specs if not is_muon_parameter(spec))
    logical_first, logical_second = logical
    _names(logical_first, specs, "logical momentum/first moment")
    _names(logical_second, remainder, "logical second moment")
    if previous is not None:
        previous, _, _ = authenticate_muon_payload(plan, variant, previous)
    momentum: dict[str, StoredMuonMomentum] = {}
    first: dict[str, FloatTensor] = {}
    second: dict[str, FloatTensor] = {}
    layout = optimizer_cohort_layout(plan)
    for spec in specs:
        captured = _moment(logical_first[spec.name], spec)
        if not is_muon_parameter(spec):
            first[spec.name] = captured
            second[spec.name] = _moment(logical_second[spec.name], spec, second=True)
        elif variant == "muon_hybrid32":
            momentum[spec.name] = captured
        else:
            prior = None if previous is None else previous.muon_momentum[spec.name]
            if prior is not None and type(prior) is not MuonMomentumEncoding:
                raise OptimizerError("8-bit Muon previous payload lost its encoding")
            _, active = parameter_cohort_activity(layout, spec, captured, frozen_cohorts)
            momentum[spec.name] = encode_muon_momentum(
                captured,
                spec.graph_role,
                previous=prior,
                active=active if frozen_cohorts else None,
            )
    return MuonHybridPayload(
        muon_momentum=MappingProxyType(momentum),
        first_moment=MappingProxyType(first),
        second_moment=MappingProxyType(second),
    )
