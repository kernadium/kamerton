"""One library-owned weight generation, compute materialization and compiled forward."""

from collections.abc import Callable
from threading import RLock
from types import TracebackType
from typing import final

import jax
from kamerton_python_shared.data_type.storage import parameter_plan_extent
from kamerton_python_shared.graph.forward_sequence import execute_completed_forwards

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import NormalizedLayoutTransform, TensorView
from kamerton_jax.kernels.compilation_port import compile_program
from kamerton_jax.kernels.conversion import _finite_conversion_result
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from ...data_type import ElementDataType
from .._composed_graph_execution import _require_finite
from .._differentiable_graph import ParameterArrays, complete_graph_forward
from .._graph_numeric_route import GraphNumericRoute, _round_bfloat16
from .._materialization_capacity import require_device_capacity
from ..forward import (
    _admit_configuration,
    _require_input,
    _require_registry,
    _require_unchanged_registry,
)
from ..parameters.parameter_registry import ParameterRegistry

_STORAGE = tensor_storage_operations()
# Derived support fixture (PROTOCOL-001 resident_forward_sequence): two distinct inputs and three
# completed calls run one reuse cycle through the same loaded owner.
_CAPABILITY_INPUT_COUNT = 2
_CAPABILITY_FORWARD_COUNT = 3


@final
class ResidentPredictionOwner:
    """Prepare weights once; execute and finish every prediction without retaining its output.

    The same GRAPH-001 function consumes physical compute arrays. Preparation is
    owned here, not cached by model shape or process; adopting a new generation
    refreshes only value-dependent arrays and keeps the compiled function.
    """

    def __init__(self, configuration: ConfigurationRecord, parameters: ParameterRegistry) -> None:
        admitted_configuration = _admit_configuration(configuration)
        admitted = admitted_configuration.configuration
        workload = admitted_configuration.workload
        if admitted.optimizer_configuration is not None or workload.loss_identity is not None:
            raise ValueError("resident prediction requires weights-only configuration")
        self._configuration = admitted
        self._workload = workload
        self._dtype = admitted_configuration.compute_dtype
        self._lock = RLock()
        model = admitted.model_configuration
        route = GraphNumericRoute(self._dtype, prepared_parameters=True)

        def prediction(
            arrays: ParameterArrays, input_array: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            # Specified: NUMERICS-001 rounds the logical BF16 input store before
            # GRAPH-001 consumes it; reduce_precision preserves that semantic
            # boundary even when the backend fuses the following projection.
            compute_input = (
                _round_bfloat16(input_array)
                if route.compute_dtype is ElementDataType.BF16
                else input_array
            )
            graph = complete_graph_forward(model, route, arrays, compute_input)
            return graph.output, graph.finite & _finite_conversion_result(compute_input)

        self._prediction: (
            Callable[[ParameterArrays, jax.Array], tuple[jax.Array, jax.Array]] | None
        ) = compile_program(prediction)
        self._parameters: ParameterRegistry | None = parameters
        self._arrays = self._prepare(parameters)
        self._generation = parameters.parameter_generation_id
        self._completed = 0

    def _prepare(self, parameters: ParameterRegistry) -> ParameterArrays:
        views = _require_registry(self._configuration, parameters)
        generation = parameters.parameter_generation_id
        route = GraphNumericRoute(self._dtype)
        master_bytes = parameter_plan_extent(self._configuration.model_configuration)[1]
        compute_bytes = 0 if self._dtype.value == "fp32" else master_bytes // 2
        require_device_capacity(
            views[0], master_bytes + compute_bytes, "resident master/compute parameters"
        )
        arrays = tuple(
            route.matrix_parameter_operand(_STORAGE.logical_array(view)) for view in views
        )
        # Synchronize the actual materialization once; never offload full weights.
        for array in arrays:
            array.block_until_ready()
            _require_finite(
                _finite_conversion_result(array), "resident prediction parameter preparation"
            )
        _require_unchanged_registry(self._configuration, parameters, views, generation)
        entries = object.__getattribute__(parameters, "_entries")
        entry_indices = object.__getattribute__(parameters, "_entry_indices")
        master_arrays = tuple(_STORAGE.logical_array(view) for view in views)
        self._parameter_views = views
        self._authenticated_parameters: ParameterRegistry | None = parameters
        self._parameter_entries = entries
        self._parameter_entry_indices = entry_indices
        self._parameter_descriptors = tuple(entry.descriptor for entry in entries)
        self._master_arrays = master_arrays
        self._master_ptrs = tuple(int(array.unsafe_buffer_pointer()) for array in master_arrays)
        self._compute_ptrs = tuple(int(array.unsafe_buffer_pointer()) for array in arrays)
        return arrays

    @property
    def completed_forward_count(self) -> int:
        return self._completed

    def __enter__(self) -> ResidentPredictionOwner:
        with self._lock:
            self._require_open()
        return self

    def __exit__(
        self,
        _error_type: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Release this model's compute arrays, weights and prepared callable exactly once."""
        with self._lock:
            self._arrays = ()
            self._parameter_views = ()
            self._authenticated_parameters = None
            self._parameter_entries = ()
            self._parameter_entry_indices = None
            self._parameter_descriptors = ()
            self._master_arrays = ()
            self._master_ptrs = ()
            self._compute_ptrs = ()
            self._parameters = None
            self._prediction = None

    def _require_open(self) -> ParameterRegistry:
        if self._parameters is None:
            raise RuntimeError("resident JAX prediction owner is closed")
        return self._parameters

    def adopt_parameters(self, parameters: ParameterRegistry) -> None:
        """Atomically refresh compute values after an explicit external training update."""
        with self._lock:
            self._require_open()
            if parameters.parameter_generation_id == self._generation:
                raise ValueError("resident prediction adoption requires a new parameter generation")
            arrays = self._prepare(parameters)
            self._parameters, self._arrays = parameters, arrays
            self._generation = parameters.parameter_generation_id

    def predict(self, input_tensor: TensorView) -> TensorView:
        """Run one fresh forward and wait for its output and strict status on this device."""
        with self._lock:
            return self._predict(input_tensor)

    def _resident_metadata_matches(self, parameters: ParameterRegistry) -> bool:
        return (
            parameters is self._authenticated_parameters
            and type(parameters) is ParameterRegistry
            and object.__getattribute__(parameters, "_parameter_generation_id") == self._generation
            and object.__getattribute__(parameters, "_generation_receipt") == self._generation
            and object.__getattribute__(parameters, "_entries") is self._parameter_entries
            and object.__getattribute__(parameters, "_entry_indices")
            is self._parameter_entry_indices
        )

    def _authenticate_resident_weights(
        self, parameters: ParameterRegistry, *, exit_check: bool
    ) -> tuple[TensorView, ...]:
        """Authenticate resident master and compute storage without recomputing full plans."""
        if not self._resident_metadata_matches(parameters):
            return self._fallback_authenticate_weights(parameters, exit_check=exit_check)
        for entry, expected_desc, expected_view, expected_array, expected_ptr in zip(
            self._parameter_entries,
            self._parameter_descriptors,
            self._parameter_views,
            self._master_arrays,
            self._master_ptrs,
            strict=True,
        ):
            if object.__getattribute__(entry, "_tensor_view") is not expected_view:
                if exit_check:
                    return self._fallback_authenticate_weights(parameters, exit_check=True)
                raise ValueError("resident prediction weights changed without adoption")
            if (
                object.__getattribute__(entry, "_descriptor") is not expected_desc
                or _STORAGE.logical_array(expected_view) is not expected_array
                or expected_array.is_deleted()
                or int(expected_array.unsafe_buffer_pointer()) != expected_ptr
            ):
                return self._fallback_authenticate_weights(parameters, exit_check=exit_check)
        if any(
            compute_array.is_deleted() or int(compute_array.unsafe_buffer_pointer()) != expected_ptr
            for compute_array, expected_ptr in zip(self._arrays, self._compute_ptrs, strict=True)
        ):
            raise ValueError("resident prediction weights changed without adoption")
        return self._parameter_views

    def _fallback_authenticate_weights(
        self, parameters: ParameterRegistry, *, exit_check: bool
    ) -> tuple[TensorView, ...]:
        if exit_check:
            _require_unchanged_registry(
                self._configuration, parameters, self._parameter_views, self._generation
            )
            return self._parameter_views
        views = _require_registry(self._configuration, parameters)
        if parameters.parameter_generation_id != self._generation:
            raise ValueError("resident prediction parameter generation changed without adoption")
        if any(
            observed is not prepared
            for observed, prepared in zip(views, self._parameter_views, strict=True)
        ):
            raise ValueError("resident prediction weights changed without adoption")
        return views

    def _predict(self, input_tensor: TensorView) -> TensorView:
        parameters = self._require_open()
        prediction = self._prediction
        if prediction is None:
            raise RuntimeError("resident JAX prediction program is closed")
        configuration = self._configuration
        views = self._authenticate_resident_weights(parameters, exit_check=False)
        _require_input(
            configuration.model_configuration,
            self._workload,
            input_tensor,
            views[0],
        )
        output, finite = prediction(self._arrays, _STORAGE.logical_array(input_tensor))
        output.block_until_ready()
        finite.block_until_ready()
        _require_finite(finite, "resident prediction forward")
        self._authenticate_resident_weights(parameters, exit_check=True)
        _STORAGE.reauthenticate_view(input_tensor)
        result = _STORAGE.admit_array(output, NormalizedLayoutTransform.identity(output.ndim))
        if result.descriptor.element_dtype is not self._dtype:
            raise RuntimeError("resident prediction output has the wrong physical compute dtype")
        self._completed += 1
        return result


def resident_forward_sequence_supported(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    inputs: tuple[TensorView, ...],
) -> None:
    """Complete the two-input, three-call cycle on one loaded owner; never infer accuracy.

    The owner advances its completion witness only after device output and status completion.
    Its prepared compute arrays and compiled callable must survive the whole cycle, so a planted
    cached return or a rebuilt owner is refused rather than advertised.
    """
    if (
        len(inputs) != _CAPABILITY_INPUT_COUNT
        or inputs[0].descriptor.storage_identity == inputs[1].descriptor.storage_identity
    ):
        raise ValueError("resident capability observation requires two distinct input stores")
    with ResidentPredictionOwner(configuration, parameters) as owner:
        arrays, program = owner._arrays, owner._prediction

        def predict(batch: TensorView, _ordinal: int) -> TensorView:
            output = owner.predict(batch)
            if (
                owner._prediction is not program
                or len(owner._arrays) != len(arrays)
                or any(
                    actual is not original
                    for actual, original in zip(owner._arrays, arrays, strict=True)
                )
            ):
                raise RuntimeError("resident observation changed loaded compute/program resources")
            return output

        execute_completed_forwards(
            inputs, _CAPABILITY_FORWARD_COUNT, predict, lambda: owner.completed_forward_count
        )
