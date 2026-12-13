"""Device-generic GRAPH-001 forward port capturing retained activation buffers."""

from std.collections import List
from std.math import isfinite
from std.memory import Pointer

from kamerton_mojo.configuration import WorkloadConfiguration
from kamerton_mojo.engine.activation_cache_identity import (
    _is_bounded_identity,
)
from kamerton_mojo.engine.device_backend import (
    ComputeBackend,
    ModelExecutionFailure,
    ModelForwardGeometry,
)
from kamerton_mojo.engine.model_forward_cache import (
    ModelBlockCache,
    ModelForwardCache,
    ModelLossCache,
    ModelNormCache,
)
from kamerton_mojo.engine.model_parameters import ModelParameters
from kamerton_mojo.engine.model_program.model_forward_program import (
    GraphForwardPort,
)


@fieldwise_init
struct ForwardOutputCapture(ImplicitlyCopyable):
    """Explicit value controlling whether forward downloads output or loss words."""

    var _mode: UInt8

    @staticmethod
    def capture() -> Self:
        return Self(UInt8(0))

    @staticmethod
    def omit() -> Self:
        return Self(UInt8(1))

    @staticmethod
    def omit_all() -> Self:
        return Self(UInt8(2))

    def should_capture(self) -> Bool:
        return self._mode == 0

    def capture_loss(self) -> Bool:
        return self._mode != 2


@fieldwise_init
struct ModelLossInput(Copyable, Movable):
    """Closed target payload for loss-free, MSE, or cross-entropy evaluation."""

    var _kind: UInt8
    var _mse_targets: List[Float32]
    var _class_indices: List[UInt32]

    @staticmethod
    def none() -> Self:
        return Self(UInt8(0), List[Float32](), List[UInt32]())

    @staticmethod
    def mse(var values: List[Float32]) -> Self:
        return Self(UInt8(1), values^, List[UInt32]())

    @staticmethod
    def cross_entropy(var classes: List[UInt32]) -> Self:
        return Self(UInt8(2), List[Float32](), classes^)

    def is_none(self) -> Bool:
        return self._kind == 0

    def is_mse(self) -> Bool:
        return self._kind == 1

    def is_cross_entropy(self) -> Bool:
        return self._kind == 2


def validate_finite_floats(values: List[Float32]) raises ModelExecutionFailure:
    for value in values:
        if not isfinite(value):
            raise ModelExecutionFailure.non_finite()


def validate_class_indices(
    classes: List[UInt32], batch_size: Int, output_width: Int
) raises ModelExecutionFailure:
    if len(classes) != batch_size:
        raise ModelExecutionFailure.usage("model_engine:target_count_mismatch")
    for selected in classes:
        if selected >= UInt32(output_width):
            raise ModelExecutionFailure.usage("class_index_out_of_range")


def validate_loss_usage(
    workload: WorkloadConfiguration,
    geometry: ModelForwardGeometry,
    loss_input: ModelLossInput,
) raises ModelExecutionFailure:
    if loss_input.is_none():
        if workload.has_loss_identity():
            raise ModelExecutionFailure.usage(
                "model_engine:prediction_only_requires_null_loss"
            )
        return
    if not workload.has_loss_identity():
        raise ModelExecutionFailure.usage("model_engine:loss_kind_mismatch")
    if workload.matches_loss_identity("mean_squared_error"):
        if not loss_input.is_mse():
            raise ModelExecutionFailure.usage("model_engine:loss_kind_mismatch")
        if len(loss_input._mse_targets) != geometry.output_count():
            raise ModelExecutionFailure.usage(
                "model_engine:target_count_mismatch"
            )
        return
    if not loss_input.is_cross_entropy():
        raise ModelExecutionFailure.usage("model_engine:loss_kind_mismatch")
    validate_class_indices(
        loss_input._class_indices, geometry.batch_size, geometry.output_width
    )


def validate_loss_input(
    workload: WorkloadConfiguration,
    geometry: ModelForwardGeometry,
    loss_input: ModelLossInput,
) raises ModelExecutionFailure:
    validate_loss_usage(workload, geometry, loss_input)
    if loss_input.is_mse():
        validate_finite_floats(loss_input._mse_targets)


def validate_forward_inputs(
    workload: WorkloadConfiguration,
    geometry: ModelForwardGeometry,
    input_values: List[Float32],
    batch_identity: String,
    loss_input: ModelLossInput,
) raises ModelExecutionFailure:
    if not _is_bounded_identity(batch_identity):
        raise ModelExecutionFailure.usage("model_engine:invalid_batch_identity")
    if len(input_values) != geometry.input_count():
        raise ModelExecutionFailure.usage("model_engine:input_count_mismatch")
    validate_loss_usage(workload, geometry, loss_input)
    validate_finite_floats(input_values)
    if loss_input.is_mse():
        validate_finite_floats(loss_input._mse_targets)


def _run_forward_norm[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut status: Backend.I32,
    geometry: ModelForwardGeometry,
    var residual: Backend.Compute,
    mut scale: Backend.Compute,
) raises -> ModelNormCache[Backend]:
    var mean_sq = backend.alloc_f32(geometry.batch_size)
    var inv_rms = backend.alloc_f32(geometry.batch_size)
    var normalized = backend.alloc_compute(geometry.residual_count())
    backend.rms_norm_forward(
        residual,
        scale,
        normalized,
        mean_sq,
        inv_rms,
        geometry.residual_dims(),
        geometry.rms_epsilon,
        status,
    )
    return ModelNormCache[Backend](residual^, mean_sq^, inv_rms^, normalized^)


struct ModelForwardPort[
    Backend: ComputeBackend,
    backend_origin: MutOrigin,
    params_origin: MutOrigin,
    status_origin: MutOrigin,
](GraphForwardPort, Movable):
    """Single GRAPH-001 forward port capturing retained activation buffers."""

    var backend: Pointer[Self.Backend, Self.backend_origin]
    var parameters: Pointer[
        ModelParameters[Self.Backend.Compute], Self.params_origin
    ]
    var status: Pointer[Self.Backend.I32, Self.status_origin]
    var geometry: ModelForwardGeometry
    var input_compute: Optional[Self.Backend.Compute]
    var current_residual: Optional[Self.Backend.Compute]
    var active_norm: Optional[ModelNormCache[Self.Backend]]
    var active_up: Optional[Self.Backend.Compute]
    var active_gate: Optional[Self.Backend.Compute]
    var active_gated: Optional[Self.Backend.Compute]
    var active_down: Optional[Self.Backend.Compute]
    var blocks: List[ModelBlockCache[Self.Backend]]
    var final_norm: Optional[ModelNormCache[Self.Backend]]
    var output: Optional[Self.Backend.Compute]
    var discarded_downs: List[Self.Backend.Compute]

    def __init__(
        out self,
        backend: Pointer[Self.Backend, Self.backend_origin],
        parameters: Pointer[
            ModelParameters[Self.Backend.Compute], Self.params_origin
        ],
        status: Pointer[Self.Backend.I32, Self.status_origin],
        geometry: ModelForwardGeometry,
        block_count: Int,
        var input_compute: Self.Backend.Compute,
    ):
        self.backend = backend
        self.parameters = parameters
        self.status = status
        self.geometry = geometry
        self.input_compute = Optional(input_compute^)
        self.current_residual = Optional[Self.Backend.Compute]()
        self.active_norm = Optional[ModelNormCache[Self.Backend]]()
        self.active_up = Optional[Self.Backend.Compute]()
        self.active_gate = Optional[Self.Backend.Compute]()
        self.active_gated = Optional[Self.Backend.Compute]()
        self.active_down = Optional[Self.Backend.Compute]()
        self.blocks = List[ModelBlockCache[Self.Backend]](capacity=block_count)
        self.final_norm = Optional[ModelNormCache[Self.Backend]]()
        self.output = Optional[Self.Backend.Compute]()
        self.discarded_downs = List[Self.Backend.Compute](capacity=block_count)

    def project_input(mut self) raises:
        var residual = self.backend[].alloc_compute(
            self.geometry.residual_count()
        )
        self.backend[].project(
            self.input_compute.value(),
            self.parameters[].input_projection_weight,
            residual,
            self.geometry.input_proj_shape(),
            self.status[],
        )
        self.current_residual = Optional(residual^)

    def normalize_block(mut self, block_index: Int) raises:
        var norm = _run_forward_norm(
            self.backend[],
            self.status[],
            self.geometry,
            self.current_residual.take(),
            self.parameters[].blocks[block_index].normalization_scale,
        )
        self.active_norm = Optional(norm^)

    def project_up(mut self, block_index: Int) raises:
        var up = self.backend[].alloc_compute(
            self.geometry.intermediate_count()
        )
        self.backend[].project(
            self.active_norm.value().normalized,
            self.parameters[].blocks[block_index].up_projection_weight,
            up,
            self.geometry.up_proj_shape(),
            self.status[],
        )
        self.active_up = Optional(up^)

    def project_gate(mut self, block_index: Int) raises:
        var gate = self.backend[].alloc_compute(
            self.geometry.intermediate_count()
        )
        self.backend[].project(
            self.active_norm.value().normalized,
            self.parameters[].blocks[block_index].gate_projection_weight,
            gate,
            self.geometry.up_proj_shape(),
            self.status[],
        )
        self.active_gate = Optional(gate^)

    def apply_swiglu(mut self, block_index: Int) raises:
        _ = block_index
        var count = self.geometry.intermediate_count()
        var gated = self.backend[].alloc_compute(count)
        self.backend[].swiglu_forward(
            self.active_up.value(),
            self.active_gate.value(),
            gated,
            count,
            self.status[],
        )
        self.active_gated = Optional(gated^)

    def project_down(mut self, block_index: Int) raises:
        var down = self.backend[].alloc_compute(self.geometry.residual_count())
        self.backend[].project(
            self.active_gated.value(),
            self.parameters[].blocks[block_index].down_projection_weight,
            down,
            self.geometry.down_proj_shape(),
            self.status[],
        )
        self.active_down = Optional(down^)

    def add_residual(mut self, block_index: Int) raises:
        _ = block_index
        var count = self.geometry.residual_count()
        var next_res = self.backend[].alloc_compute(count)
        var down = self.active_down.take()
        self.backend[].residual_forward(
            self.active_norm.value().residual_stream,
            down,
            next_res,
            count,
            self.status[],
        )
        self.discarded_downs.append(down^)
        self.current_residual = Optional(next_res^)

    def finish_block(mut self, block_index: Int) raises:
        _ = block_index
        self.blocks.append(
            ModelBlockCache[Self.Backend](
                self.active_norm.take(),
                self.active_up.take(),
                self.active_gate.take(),
                self.active_gated.take(),
            )
        )

    def normalize_final(mut self) raises:
        var norm = _run_forward_norm(
            self.backend[],
            self.status[],
            self.geometry,
            self.current_residual.take(),
            self.parameters[].final_normalization_scale,
        )
        self.final_norm = Optional(norm^)

    def project_output_biased(mut self) raises:
        var out = self.backend[].alloc_compute(self.geometry.output_count())
        self.backend[].project_biased(
            self.final_norm.value().normalized,
            self.parameters[].output_projection_weight,
            self.parameters[].output_bias[0],
            out,
            self.geometry.output_proj_shape(),
            self.status[],
        )
        self.output = Optional(out^)

    def project_output_bias_free(mut self) raises:
        var out = self.backend[].alloc_compute(self.geometry.output_count())
        self.backend[].project(
            self.final_norm.value().normalized,
            self.parameters[].output_projection_weight,
            out,
            self.geometry.output_proj_shape(),
            self.status[],
        )
        self.output = Optional(out^)

    def into_cache(
        deinit self,
        parameter_generation_id: String,
        batch_identity: String,
        var output: Self.Backend.Compute,
        var loss_cache: ModelLossCache[Self.Backend],
    ) -> ModelForwardCache[Self.Backend]:
        return ModelForwardCache[Self.Backend](
            parameter_generation_id,
            batch_identity,
            self.input_compute.take(),
            self.blocks^,
            self.final_norm.take(),
            output^,
            loss_cache^,
        )
