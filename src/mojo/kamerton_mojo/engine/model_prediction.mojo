"""Device-generic resident prediction owner shared by CPU and MAX GPU."""

from std.collections import List
from std.math import isfinite
from std.memory import Pointer

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.data_type import ElementDataType, TensorView
from kamerton_mojo.engine.activation_cache_identity import (
    _is_bounded_identity,
)
from kamerton_mojo.engine.device_backend import (
    BatchWidth,
    ComputeBackend,
    ModelExecutionFailure,
    ModelForwardGeometry,
    ProjectionShape,
)
from kamerton_mojo.engine.forward_work_witness import (
    forward_projection_count,
)
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.model_parameters import (
    ModelParameters,
    load_master_parameters,
    prepare_compute_parameters,
)
from kamerton_mojo.engine.model_program.model_forward_program import (
    GraphForwardPort,
    execute_graph_forward,
)
from kamerton_mojo.engine.parameter_registry import (
    _ParameterGenerationValidity,
)


def _same_model_geometry(
    left: ModelConfiguration, right: ModelConfiguration
) -> Bool:
    return (
        left.input_width() == right.input_width()
        and left.model_width() == right.model_width()
        and left.intermediate_width() == right.intermediate_width()
        and left.block_count() == right.block_count()
        and left.output_width() == right.output_width()
        and left.output_bias() == right.output_bias()
        and left.rms_epsilon() == right.rms_epsilon()
    )


struct ModelPredictionScratch[Backend: ComputeBackend](Movable):
    """Pre-allocated ping-pong prediction workspace over any ComputeBackend."""

    var input_source: Self.Backend.F32
    var input_compute: Self.Backend.Compute
    var even_residual: Self.Backend.Compute
    var odd_residual: Self.Backend.Compute
    var mean_square: Self.Backend.F32
    var inverse_rms: Self.Backend.F32
    var normalized: Self.Backend.Compute
    var up_projection: Self.Backend.Compute
    var gate_projection: Self.Backend.Compute
    var gated_activation: Self.Backend.Compute
    var down_projection: Self.Backend.Compute
    var output: Self.Backend.Compute
    var status: Self.Backend.I32

    def __init__(
        out self,
        backend: Self.Backend,
        model: ModelConfiguration,
        workload: WorkloadConfiguration,
    ) raises:
        var batch = Int(workload.batch_size())
        var input_count = batch * Int(model.input_width())
        var residual_count = batch * Int(model.model_width())
        var intermediate_count = batch * Int(model.intermediate_width())
        var output_count = batch * Int(model.output_width())
        self.input_source = backend.alloc_f32(input_count)
        self.input_compute = backend.alloc_compute(input_count)
        self.even_residual = backend.alloc_compute(residual_count)
        self.odd_residual = backend.alloc_compute(residual_count)
        self.mean_square = backend.alloc_f32(batch)
        self.inverse_rms = backend.alloc_f32(batch)
        self.normalized = backend.alloc_compute(residual_count)
        self.up_projection = backend.alloc_compute(intermediate_count)
        self.gate_projection = backend.alloc_compute(intermediate_count)
        self.gated_activation = backend.alloc_compute(intermediate_count)
        self.down_projection = backend.alloc_compute(residual_count)
        self.output = backend.alloc_compute(output_count)
        self.status = backend.alloc_i32(1)


def _run_rms_norm[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut residual: Backend.Compute,
    mut scale: Backend.Compute,
    mut normalized: Backend.Compute,
    mut mean_square: Backend.F32,
    mut inverse_rms: Backend.F32,
    mut status: Backend.I32,
    geometry: ModelForwardGeometry,
) raises:
    backend.rms_norm_forward(
        residual,
        scale,
        normalized,
        mean_square,
        inverse_rms,
        geometry.residual_dims(),
        geometry.rms_epsilon,
        status,
    )


def _normalize_ping_pong[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut scratch: ModelPredictionScratch[Backend],
    mut scale: Backend.Compute,
    geometry: ModelForwardGeometry,
    step_index: Int,
) raises:
    if step_index % 2 == 0:
        _run_rms_norm(
            backend,
            scratch.even_residual,
            scale,
            scratch.normalized,
            scratch.mean_square,
            scratch.inverse_rms,
            scratch.status,
            geometry,
        )
    else:
        _run_rms_norm(
            backend,
            scratch.odd_residual,
            scale,
            scratch.normalized,
            scratch.mean_square,
            scratch.inverse_rms,
            scratch.status,
            geometry,
        )


struct ModelPredictionPort[
    Backend: ComputeBackend,
    backend_origin: MutOrigin,
    scratch_origin: MutOrigin,
    params_origin: MutOrigin,
](GraphForwardPort, Movable):
    """Single GRAPH-001 prediction port shared across CPU, MAX GPU, FP32, BF16."""

    var backend: Pointer[Self.Backend, Self.backend_origin]
    var scratch: Pointer[
        ModelPredictionScratch[Self.Backend], Self.scratch_origin
    ]
    var parameters: Pointer[
        ModelParameters[Self.Backend.Compute], Self.params_origin
    ]
    var geometry: ModelForwardGeometry
    var block_count: Int

    def __init__(
        out self,
        backend: Pointer[Self.Backend, Self.backend_origin],
        scratch: Pointer[
            ModelPredictionScratch[Self.Backend], Self.scratch_origin
        ],
        parameters: Pointer[
            ModelParameters[Self.Backend.Compute], Self.params_origin
        ],
        geometry: ModelForwardGeometry,
        block_count: Int,
    ):
        self.backend = backend
        self.scratch = scratch
        self.parameters = parameters
        self.geometry = geometry
        self.block_count = block_count

    def project_input(mut self) raises:
        self.backend[].project(
            self.scratch[].input_compute,
            self.parameters[].input_projection_weight,
            self.scratch[].even_residual,
            ProjectionShape(
                self.geometry.batch_size,
                self.geometry.input_width,
                self.geometry.model_width,
            ),
            self.scratch[].status,
        )

    def normalize_block(mut self, block_index: Int) raises:
        _normalize_ping_pong(
            self.backend[],
            self.scratch[],
            self.parameters[].blocks[block_index].normalization_scale,
            self.geometry,
            block_index,
        )

    def project_up(mut self, block_index: Int) raises:
        self.backend[].project(
            self.scratch[].normalized,
            self.parameters[].blocks[block_index].up_projection_weight,
            self.scratch[].up_projection,
            ProjectionShape(
                self.geometry.batch_size,
                self.geometry.model_width,
                self.geometry.intermediate_width,
            ),
            self.scratch[].status,
        )

    def project_gate(mut self, block_index: Int) raises:
        self.backend[].project(
            self.scratch[].normalized,
            self.parameters[].blocks[block_index].gate_projection_weight,
            self.scratch[].gate_projection,
            ProjectionShape(
                self.geometry.batch_size,
                self.geometry.model_width,
                self.geometry.intermediate_width,
            ),
            self.scratch[].status,
        )

    def apply_swiglu(mut self, block_index: Int) raises:
        _ = block_index
        self.backend[].swiglu_forward(
            self.scratch[].up_projection,
            self.scratch[].gate_projection,
            self.scratch[].gated_activation,
            self.geometry.intermediate_count(),
            self.scratch[].status,
        )

    def project_down(mut self, block_index: Int) raises:
        self.backend[].project(
            self.scratch[].gated_activation,
            self.parameters[].blocks[block_index].down_projection_weight,
            self.scratch[].down_projection,
            ProjectionShape(
                self.geometry.batch_size,
                self.geometry.intermediate_width,
                self.geometry.model_width,
            ),
            self.scratch[].status,
        )

    def add_residual(mut self, block_index: Int) raises:
        var count = self.geometry.residual_count()
        if block_index % 2 == 0:
            self.backend[].residual_forward(
                self.scratch[].even_residual,
                self.scratch[].down_projection,
                self.scratch[].odd_residual,
                count,
                self.scratch[].status,
            )
        else:
            self.backend[].residual_forward(
                self.scratch[].odd_residual,
                self.scratch[].down_projection,
                self.scratch[].even_residual,
                count,
                self.scratch[].status,
            )

    def finish_block(mut self, block_index: Int) raises:
        _ = block_index

    def normalize_final(mut self) raises:
        _normalize_ping_pong(
            self.backend[],
            self.scratch[],
            self.parameters[].final_normalization_scale,
            self.geometry,
            self.block_count,
        )

    def project_output_biased(mut self) raises:
        self.backend[].project_biased(
            self.scratch[].normalized,
            self.parameters[].output_projection_weight,
            self.parameters[].output_bias[0],
            self.scratch[].output,
            ProjectionShape(
                self.geometry.batch_size,
                self.geometry.model_width,
                self.geometry.output_width,
            ),
            self.scratch[].status,
        )

    def project_output_bias_free(mut self) raises:
        self.backend[].project(
            self.scratch[].normalized,
            self.parameters[].output_projection_weight,
            self.scratch[].output,
            ProjectionShape(
                self.geometry.batch_size,
                self.geometry.model_width,
                self.geometry.output_width,
            ),
            self.scratch[].status,
        )


def _validate_prediction_input(
    values: List[Float32],
    batch_identity: String,
    expected_inputs: Int,
) raises ModelExecutionFailure:
    if not _is_bounded_identity(batch_identity):
        raise ModelExecutionFailure.usage(
            "model_prediction:invalid_batch_identity"
        )
    if len(values) != expected_inputs:
        raise ModelExecutionFailure.usage(
            "model_prediction:input_count_mismatch"
        )
    for value in values:
        if not isfinite(value):
            raise ModelExecutionFailure.non_finite()


def _prepare_owner_parameters[
    Backend: ComputeBackend
](
    mut backend: Backend,
    source: InitializedEngine,
    mut status: Backend.I32,
) raises ModelExecutionFailure -> ModelParameters[Backend.Compute]:
    var masters = load_master_parameters(backend, source)
    var prepared: ModelParameters[Backend.Compute]
    var status_code: Int32
    try:
        backend.reset_status(status)
        prepared = prepare_compute_parameters(
            backend, masters, source.model_configuration().output_bias(), status
        )
        status_code = backend.read_status(status)
        _ = masters^
    except error:
        raise ModelExecutionFailure.execution(String(error))
    if status_code != 0:
        raise ModelExecutionFailure.non_finite()
    return prepared^


struct ModelPredictionOwner[Backend: ComputeBackend](Movable):
    """Single resident prediction owner parameterized over ComputeBackend."""

    var _backend: Self.Backend
    var _parameters: ModelParameters[Self.Backend.Compute]
    var _scratch: ModelPredictionScratch[Self.Backend]
    var _model: ModelConfiguration
    var _workload: WorkloadConfiguration
    var _output_dimensions: List[UInt64]
    var _generation_validity: _ParameterGenerationValidity
    var _parameter_generation_id: String
    var _completed: UInt64
    var _preparation_count: UInt64

    def __init__(
        out self,
        var backend: Self.Backend,
        source: InitializedEngine,
        workload: WorkloadConfiguration,
    ) raises ModelExecutionFailure:
        if workload.has_loss_identity():
            raise ModelExecutionFailure.usage(
                "model_prediction:requires_weights_only"
            )
        var model = source.model_configuration()
        var validity = source._parameter_registry._generation_validity
        var scratch: ModelPredictionScratch[Self.Backend]
        try:
            scratch = ModelPredictionScratch[Self.Backend](
                backend, model, workload
            )
        except error:
            raise ModelExecutionFailure.execution(String(error))
        var parameters = _prepare_owner_parameters(
            backend, source, scratch.status
        )
        if not validity.is_current():
            raise ModelExecutionFailure.execution(
                "model_prediction:parameter_generation_mismatch"
            )
        var output_dimensions: List[UInt64] = [
            UInt64(workload.batch_size()),
            UInt64(model.output_width()),
        ]
        self._backend = backend^
        self._parameters = parameters^
        self._scratch = scratch^
        self._model = model
        self._workload = workload
        self._output_dimensions = output_dimensions^
        self._generation_validity = validity
        self._parameter_generation_id = source.parameter_generation_id()
        self._completed = 0
        self._preparation_count = 1

    def adopt(mut self, source: InitializedEngine) raises ModelExecutionFailure:
        """Prepare privately; any refusal leaves the prior owner intact."""
        if not _same_model_geometry(self._model, source.model_configuration()):
            raise ModelExecutionFailure.execution(
                "model_prediction:model_mismatch"
            )
        var validity = source._parameter_registry._generation_validity
        var candidate = _prepare_owner_parameters(
            self._backend, source, self._scratch.status
        )
        if not validity.is_current():
            raise ModelExecutionFailure.execution(
                "model_prediction:parameter_generation_mismatch"
            )
        self._parameters = candidate^
        self._generation_validity = validity
        self._parameter_generation_id = source.parameter_generation_id()
        self._preparation_count += 1

    def completed_forward_count(self) -> UInt64:
        return self._completed

    def compute_preparation_count(self) -> UInt64:
        return self._preparation_count

    def completed_projection_count(self) -> UInt64:
        return self._backend.completed_projection_count()

    def parameter_generation_id(self) -> String:
        return self._parameter_generation_id

    def storage_dtype_identifier(self) -> String:
        return self._backend.storage_dtype_identifier()

    def predict_bits(
        mut self, values: List[Float32], batch_identity: String
    ) raises ModelExecutionFailure -> List[UInt64]:
        if not self._generation_validity.is_current():
            raise ModelExecutionFailure.execution(
                "model_prediction:parameter_generation_mismatch"
            )
        var expected_inputs = Int(self._workload.batch_size()) * Int(
            self._model.input_width()
        )
        _validate_prediction_input(values, batch_identity, expected_inputs)
        var before = self.completed_projection_count()
        var result: Tuple[List[UInt64], Int32]
        var block_count = Int(self._model.block_count())
        try:
            self._backend.reset_status(self._scratch.status)
            self._backend.upload_f32_into(values, self._scratch.input_source)
            self._backend.prepare_compute_from_f32(
                self._scratch.input_source,
                self._scratch.input_compute,
                self._scratch.status,
            )
            var geometry = ModelForwardGeometry.from_model(
                self._model, Int(self._workload.batch_size())
            )
            var port = ModelPredictionPort[Self.Backend](
                Pointer(to=self._backend),
                Pointer(to=self._scratch),
                Pointer(to=self._parameters),
                geometry,
                block_count,
            )
            execute_graph_forward(port, block_count, self._model.output_bias())
            result = self._backend.download_compute_bits_and_status(
                self._scratch.output, self._scratch.status
            )
        except error:
            raise ModelExecutionFailure.execution(String(error))
        if result[1] != 0:
            raise ModelExecutionFailure.non_finite()
        if (
            self.completed_projection_count() - before
            != forward_projection_count(block_count)
        ):
            raise ModelExecutionFailure.execution(
                "model_prediction:incomplete_forward_work"
            )
        if not self._generation_validity.is_current():
            raise ModelExecutionFailure.execution(
                "model_prediction:parameter_generation_mismatch"
            )
        self._completed += 1
        return result[0].copy()

    def predict_view(
        mut self, values: List[Float32], batch_identity: String
    ) raises ModelExecutionFailure -> TensorView:
        var bits = self.predict_bits(values, batch_identity)
        var dtype: ElementDataType
        try:
            dtype = ElementDataType.from_identifier(
                self._backend.storage_dtype_identifier()
            )
            return TensorView.contiguous(
                bits^, self._output_dimensions.copy(), dtype
            )
        except _:
            raise ModelExecutionFailure.execution(
                "model_prediction:output_view_construction_failed"
            )
