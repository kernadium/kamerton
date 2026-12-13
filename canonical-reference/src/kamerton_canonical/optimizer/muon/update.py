"""Muon matrix recurrence and shared-rate decay/delta over complete cohort masks."""

import numpy as np
from numpy.typing import NDArray

from ...configuration import OptimizerConfiguration
from ...configuration.optimizer import _is_muon_variant, _revalidate_optimizer_configuration
from ...data_type import FloatTensor
from ...data_type.binary32 import binary32_from_bits
from ..ports import OptimizerError
from . import arithmetic
from .newton_schulz import orthogonalize_muon_direction

# contract: fixed match-RMS factor0.2, not a learning-recipe option (OPT-STATE-001).
_MATCH_RMS_FACTOR = binary32_from_bits(0x3E4CCCCD)


def _momentum_direction(
    gradient: FloatTensor,
    previous: FloatTensor,
    momentum: float,
    active: NDArray[np.bool_],
) -> tuple[FloatTensor, FloatTensor]:
    next_momentum = previous.copy()
    direction = np.zeros(gradient.shape, dtype=np.float32)
    innovation_factor = arithmetic.subtract(1.0, momentum)
    for output_row, input_column in np.ndindex(gradient.shape):
        if not active[output_row, input_column]:
            continue
        retained = arithmetic.multiply(momentum, float(previous[output_row, input_column]))
        innovation = arithmetic.multiply(
            innovation_factor, float(gradient[output_row, input_column])
        )
        updated = arithmetic.add(retained, innovation)
        nesterov_component = arithmetic.multiply(momentum, updated)
        direction[output_row, input_column] = arithmetic.add(innovation, nesterov_component)
        next_momentum[output_row, input_column] = updated
    return next_momentum, direction


def update_muon_matrix(
    *,
    parameter: FloatTensor,
    gradient: FloatTensor,
    previous_momentum: FloatTensor,
    configuration: OptimizerConfiguration,
    active: NDArray[np.bool_],
) -> tuple[FloatTensor, FloatTensor]:
    """Return private master/momentum candidates; frozen values never participate."""
    configuration = _revalidate_optimizer_configuration(configuration)
    momentum = configuration.momentum
    if not _is_muon_variant(configuration.optimizer_variant) or momentum is None:
        raise OptimizerError("Muon matrix update requires an explicit Muon configuration")
    captured = arithmetic.require_matrix(parameter, "Muon master")
    gradient = arithmetic.require_matrix(gradient, "Muon gradient")
    previous_momentum = arithmetic.require_matrix(previous_momentum, "Muon momentum")
    if (
        gradient.shape != captured.shape
        or previous_momentum.shape != captured.shape
        or not isinstance(active, np.ndarray)
        or active.dtype != np.dtype(np.bool_)
        or active.shape != captured.shape
    ):
        raise OptimizerError("Muon operand shapes or cohort mask disagree")
    if not bool(active.any()):
        return captured, previous_momentum
    next_momentum, direction = _momentum_direction(gradient, previous_momentum, momentum, active)
    orthogonal = orthogonalize_muon_direction(direction)
    # Orthogonalization couples active coordinates but cannot update frozen ones.
    orthogonal[~active] = np.float32(0.0)
    extent = arithmetic.round_binary32(max(captured.shape))
    shape_factor = arithmetic.multiply(_MATCH_RMS_FACTOR, arithmetic.square_root(extent))
    adjusted_rate = arithmetic.multiply(configuration.learning_rate, shape_factor)
    decay_fraction = arithmetic.multiply(configuration.learning_rate, configuration.weight_decay)
    multiplier = arithmetic.subtract(1.0, decay_fraction)
    for output_row, input_column in np.ndindex(captured.shape):
        if active[output_row, input_column]:
            decayed = arithmetic.multiply(float(captured[output_row, input_column]), multiplier)
            delta = arithmetic.multiply(adjusted_rate, float(orthogonal[output_row, input_column]))
            captured[output_row, input_column] = arithmetic.subtract(decayed, delta)
    return captured, next_momentum
