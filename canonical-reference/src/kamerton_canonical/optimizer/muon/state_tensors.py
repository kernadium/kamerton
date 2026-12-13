"""Exact Muon TensorPack names and rank-two scales, with no binary schema change."""

from collections.abc import Mapping
from typing import cast

import numpy as np

from ...configuration import OptimizerVariant
from ...data_type import FloatTensor
from ...tensorpack import TensorDType
from ..ports import (
    OptimizerParameterPlan,
    OptimizerParameterSpec,
    optimizer_parameter_specifications,
)
from .blocks import is_muon_parameter, muon_scale_shape
from .codec import MuonMomentumEncoding
from .payload import MuonHybridPayload, StoredMuonMomentum
from .storage import authenticate_muon_payload

type StateLayoutEntry = tuple[str, TensorDType, tuple[int, ...]]


def muon_parameter_layout(
    spec: OptimizerParameterSpec,
    variant: OptimizerVariant,
) -> tuple[StateLayoutEntry, ...]:
    if not is_muon_parameter(spec):
        return tuple(
            (f"{spec.name}.{moment}", TensorDType.FP32, spec.shape)
            for moment in ("first_moment", "second_moment")
        )
    prefix = f"{spec.name}.muon_momentum"
    if variant == "muon_hybrid32":
        return ((prefix, TensorDType.FP32, spec.shape),)
    return (
        (f"{prefix}.moment_code", TensorDType.UINT8, spec.shape),
        (f"{prefix}.moment_scale", TensorDType.FP32, muon_scale_shape(spec.shape, spec.graph_role)),
    )


def muon_payload_tensors(
    plan: OptimizerParameterPlan,
    variant: OptimizerVariant,
    payload: MuonHybridPayload,
) -> dict[str, np.ndarray]:
    stored, _, _ = authenticate_muon_payload(plan, variant, payload)
    tensors: dict[str, np.ndarray] = {}
    for spec in optimizer_parameter_specifications(plan):
        if not is_muon_parameter(spec):
            tensors[f"{spec.name}.first_moment"] = stored.first_moment[spec.name]
            tensors[f"{spec.name}.second_moment"] = stored.second_moment[spec.name]
            continue
        momentum = stored.muon_momentum[spec.name]
        prefix = f"{spec.name}.muon_momentum"
        if type(momentum) is MuonMomentumEncoding:
            tensors[f"{prefix}.moment_code"] = momentum.moment_code
            tensors[f"{prefix}.moment_scale"] = momentum.moment_scale
        else:
            tensors[prefix] = momentum
    return tensors


def muon_payload_from_tensors(
    plan: OptimizerParameterPlan,
    variant: OptimizerVariant,
    tensors: Mapping[str, np.ndarray],
) -> MuonHybridPayload:
    momentum: dict[str, StoredMuonMomentum] = {}
    first: dict[str, FloatTensor] = {}
    second: dict[str, FloatTensor] = {}
    for spec in optimizer_parameter_specifications(plan):
        if not is_muon_parameter(spec):
            first[spec.name] = cast(FloatTensor, tensors[f"{spec.name}.first_moment"])
            second[spec.name] = cast(FloatTensor, tensors[f"{spec.name}.second_moment"])
        elif variant == "muon_hybrid32":
            momentum[spec.name] = cast(FloatTensor, tensors[f"{spec.name}.muon_momentum"])
        else:
            prefix = f"{spec.name}.muon_momentum"
            momentum[spec.name] = MuonMomentumEncoding(
                parameter_role=spec.graph_role,
                moment_code=tensors[f"{prefix}.moment_code"],
                moment_scale=cast(FloatTensor, tensors[f"{prefix}.moment_scale"]),
            )
    payload = MuonHybridPayload(muon_momentum=momentum, first_moment=first, second_moment=second)
    return authenticate_muon_payload(plan, variant, payload)[0]
