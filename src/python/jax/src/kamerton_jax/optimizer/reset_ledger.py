"""Engine-typed ledger adapter; the saved family mechanism counts as one implementation."""

from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
)
from kamerton_python_shared.neuron_reset.ledger import ResetLedgerReader

from kamerton_jax.configuration import ModelConfiguration

from .errors import OptimizerStateError, OptimizerStateErrorCode

_ledger_reader = ResetLedgerReader(
    lambda error: OptimizerStateError(OptimizerStateErrorCode(error.code), str(error))
)


def advance_generation_ledger(
    model: ModelConfiguration, ledger: object, selected_coordinates: object
) -> NeuronResetGenerationLedger:
    """Advance the caller's admitted ledger, retaining the JAX typed refusal."""
    return _ledger_reader.advance(model, ledger, selected_coordinates)


__all__ = ["advance_generation_ledger"]
