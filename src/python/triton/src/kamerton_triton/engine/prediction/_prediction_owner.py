"""Weights-only prediction lifetime, independent of any public sequence/timing protocol."""

from typing import final

from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.kernels._nonfinite import (
    begin_nonfinite_phase,
    complete_nonfinite_phase,
)

from .._execution_route import compute_element_dtype
from .._materialization_capacity import require_prediction_capacity
from .._owned_tensor import BorrowedTensorEpoch, BorrowedTensorMutationError, EngineDevice
from ..errors import GraphForwardError, GraphForwardErrorCode
from ..forward import (
    _admit_forward_configuration,
    _ForwardExecution,
    _require_batch_identity,
    _require_input,
    _require_registry,
)
from ..parameters._compute_parameters import ComputeParameterRegistry, create_compute_parameters
from ..parameters.parameter_registry import ParameterRegistry
from .prediction import PredictionResult, _execute_prediction

# Capability fixture: two distinct inputs repeated twice, not a workload/count admission ceiling.
_CAPABILITY_CYCLE_INPUTS = 2
_CAPABILITY_CYCLE_REPETITIONS = 2


@final
class ResidentPredictionOwner:
    """Retain one immutable weight generation and its once-materialized compute views."""

    __slots__ = (
        "_completed",
        "_compute",
        "_configuration",
        "_configuration_sha256",
        "_generation",
        "_master_anchor",
        "_parameter_entries",
        "_parameter_indices",
        "_parameter_operations",
        "_parameters",
        "_weights",
    )

    def __init__(self, configuration: AdmittedConfiguration, parameters: ParameterRegistry) -> None:
        admitted = _admit_forward_configuration(configuration)
        if (
            admitted.optimizer_configuration is not None
            or admitted.require_workload().loss_identity is not None
        ):
            raise GraphForwardError(
                GraphForwardErrorCode.INVALID_CONFIGURATION,
                "resident prediction requires an output-only weights configuration",
            )
        master_views = _require_registry(admitted, parameters)
        operations = parameters.device_operations
        dtype = compute_element_dtype(admitted)
        require_prediction_capacity(
            admitted.model_configuration, EngineDevice(master_views[0], operations), dtype
        )
        original = BorrowedTensorEpoch.capture(master_views, operations)
        if dtype is ElementDataType.FP32:
            compute = ComputeParameterRegistry(parameters, master_views, dtype)
            compute.authenticate()
        else:
            phase = begin_nonfinite_phase(master_views[0])
            compute = create_compute_parameters(parameters, dtype, phase)
            complete_nonfinite_phase(phase, "resident_prediction.weights")
        original.require_unchanged()
        views = master_views if dtype is ElementDataType.FP32 else (*master_views, *compute.views)
        self._weights = BorrowedTensorEpoch.capture(views, operations)
        self._configuration = admitted
        self._configuration_sha256 = admitted.configuration_sha256
        self._parameters = parameters
        self._generation = parameters.parameter_generation_id
        self._parameter_entries = object.__getattribute__(parameters, "_entries")
        self._parameter_indices = object.__getattribute__(parameters, "_entry_indices")
        self._parameter_operations = object.__getattribute__(parameters, "_device_operations")
        self._master_anchor = master_views[0]
        self._compute = compute
        self._completed = 0

    @property
    def completed_forward_count(self) -> int:
        """Count only completed, authenticated forward publications, never requested work."""
        return self._completed

    def adopt_parameters(self, parameters: ParameterRegistry) -> None:
        """Atomically prepare an explicitly authenticated new external generation.

        This weights-only owner has no managed training loop. Its external
        updater must adopt the newly published registry; mutation of a retained
        master/compute view is never treated as an authorized training update.
        """
        if parameters.parameter_generation_id == self._parameters.parameter_generation_id:
            raise GraphForwardError(
                GraphForwardErrorCode.BORROWED_VALUE_CHANGED,
                "resident prediction adoption requires a new parameter generation",
            )
        candidate = ResidentPredictionOwner(self._configuration, parameters)
        self._parameters = candidate._parameters
        self._generation = candidate._generation
        self._parameter_entries = candidate._parameter_entries
        self._parameter_indices = candidate._parameter_indices
        self._parameter_operations = candidate._parameter_operations
        self._master_anchor = candidate._master_anchor
        self._compute = candidate._compute
        self._weights = candidate._weights

    def _require_resident_binding(self, configuration: AdmittedConfiguration) -> None:
        if (
            type(self._parameters) is not ParameterRegistry
            or self._parameters.parameter_generation_id != self._generation
            or object.__getattribute__(self._parameters, "_entries") is not self._parameter_entries
            or object.__getattribute__(self._parameters, "_entry_indices")
            is not self._parameter_indices
            or object.__getattribute__(self._parameters, "_device_operations")
            is not self._parameter_operations
        ):
            _require_registry(configuration, self._parameters)
            raise GraphForwardError(
                GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY,
                "resident parameter registry changed without adopt_parameters",
            )

    def predict(self, input_tensor: TensorView, *, batch_identity: str) -> PredictionResult:
        """Execute every call freshly without retaining inputs, outputs or backward state."""
        configuration = (
            self._configuration
            if self._configuration.configuration_sha256 == self._configuration_sha256
            else _admit_forward_configuration(self._configuration)
        )
        batch = _require_batch_identity(batch_identity)
        self._require_resident_binding(configuration)
        # Authenticate every resident master and compute weight at entry; _publish_prediction
        # authenticates the same views plus input_tensor again before returning any result.
        try:
            self._weights.require_unchanged()
        except BorrowedTensorMutationError as error:
            raise GraphForwardError(
                GraphForwardErrorCode.BORROWED_VALUE_CHANGED,
                "resident prediction weights changed after materialization",
            ) from error
        operations = self._parameters.device_operations
        _require_input(configuration, input_tensor, EngineDevice(self._master_anchor, operations))
        input_version = operations.mutation_version(input_tensor)
        borrowed = BorrowedTensorEpoch(
            (*self._weights.views, input_tensor),
            (*self._weights.versions, input_version),
            operations,
        )
        phase = begin_nonfinite_phase(input_tensor)
        execution = _ForwardExecution(
            configuration.configuration_sha256,
            configuration,
            self._compute,
            KernelExecutionScope(batch, self._generation),
            phase,
            operations,
        )
        result = _execute_prediction(
            execution, input_tensor, None, borrowed, "resident_prediction.predict"
        )
        self._require_resident_binding(configuration)
        self._completed += 1
        return result


def resident_forward_sequence_supported(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    inputs: tuple[TensorView, ...],
) -> None:
    """Execute two minimal cycles through this library owner and its real launch witness.

    Callers supply distinct admitted inputs. This proves only this executed
    route's resident contract, never numerical qualification or performance.
    """
    if len(inputs) < _CAPABILITY_CYCLE_INPUTS or len(
        {view.descriptor.storage_identity for view in inputs}
    ) != len(inputs):
        raise ValueError("resident capability probe requires distinct input storage")
    owner = ResidentPredictionOwner(configuration, parameters)
    for ordinal in range(_CAPABILITY_CYCLE_REPETITIONS * len(inputs)):
        owner.predict(
            inputs[ordinal % len(inputs)], batch_identity=f"resident-capability-{ordinal}"
        )
