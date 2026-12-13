"""Engine-typed adapter over the one family reset-ledger advance."""

from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
)
from kamerton_python_shared.neuron_reset.ledger import ResetLedgerReader

from kamerton_triton.configuration import ModelConfiguration

from .errors import OptimizerStateError, OptimizerStateErrorCode

_ledger_reader = ResetLedgerReader(
    lambda error: OptimizerStateError(OptimizerStateErrorCode(error.code), str(error))
)


def advance_generation_ledger(
    model: ModelConfiguration, ledger: object, selected_coordinates: object
) -> NeuronResetGenerationLedger:
    """Advance one declared ledger while retaining this engine's refusal type."""
    return _ledger_reader.advance(model, ledger, selected_coordinates)


__all__ = ["advance_generation_ledger"]
