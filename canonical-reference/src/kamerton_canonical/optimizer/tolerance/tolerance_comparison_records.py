"""Optimizer judge state views; no mutation or numerical producing operation."""

from collections.abc import Mapping
from dataclasses import dataclass

from ...data_type import FloatTensor
from ..ports import OptimizerParameterSpec
from ..update.core import UpdateCohortAgeState
from .tolerance_types import OptimizerTensorTolerance

type _AssetRow = tuple[
    OptimizerParameterSpec,
    OptimizerTensorTolerance,
    OptimizerTensorTolerance,
    OptimizerTensorTolerance,
]
type _AssetRows = tuple[_AssetRow, ...]


@dataclass(frozen=True, slots=True)
class _ComparisonState:
    rows: _AssetRows
    golden_parameters: Mapping[str, FloatTensor]
    candidate_parameters: Mapping[str, FloatTensor]
    golden_first: Mapping[str, FloatTensor]
    golden_second: Mapping[str, FloatTensor]
    candidate_first: Mapping[str, FloatTensor]
    candidate_second: Mapping[str, FloatTensor]
    golden_ages: UpdateCohortAgeState
    candidate_ages: UpdateCohortAgeState
