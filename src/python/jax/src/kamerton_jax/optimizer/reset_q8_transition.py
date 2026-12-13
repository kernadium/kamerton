"""Private grouped q8 moment reset assembly for one python_jax transaction."""

from collections.abc import Callable
from functools import partial

from kamerton_python_shared.optimizer.reset.transport import Q8MomentResetter, Q8ResetSelection

from kamerton_jax.data_type import TensorView

from .reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
    ResetBlockwiseQ8MomentsRequest,
)
from .reset_records import ResetTensorAxis
from .state import _OPTIMIZER_STATE_TYPES, OptimizerParameterMomentState

_q8_resetter = Q8MomentResetter(
    state_types=_OPTIMIZER_STATE_TYPES,
    parameter_state_type=OptimizerParameterMomentState,
)


def reset_q8_moments(
    previous: OptimizerParameterMomentState,
    *,
    axis: ResetTensorAxis,
    fixed_indices: tuple[int, ...],
    codebooks: tuple[TensorView, TensorView],
    execute: Callable[[OptimizerResetProgramRequest], ExecutedOptimizerResetProgramReceipt],
) -> OptimizerParameterMomentState:
    """Reset every selected slice, then encode each touched q8 block once."""

    signed_codebook, unsigned_codebook = codebooks
    return _q8_resetter.reset(
        previous,
        selection=Q8ResetSelection(axis=axis, fixed_indices=fixed_indices),
        construct_request=partial(
            ResetBlockwiseQ8MomentsRequest,
            signed_codebook=signed_codebook,
            unsigned_codebook=unsigned_codebook,
        ),
        execute=execute,
    )


__all__ = ["reset_q8_moments"]
