"""Native typed refusal binding for the family reset-material reader."""

from kamerton_python_shared.neuron_reset.material import ResetMaterialReader

from .errors import OptimizerStateError, OptimizerStateErrorCode

material_reader = ResetMaterialReader(
    lambda error: OptimizerStateError(OptimizerStateErrorCode(error.code), str(error))
)
