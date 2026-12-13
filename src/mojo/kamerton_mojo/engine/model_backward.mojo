"""Device-generic GRAPH-001 reverse port shared by CPU and MAX GPU."""

from std.collections import List
from std.memory import Pointer

from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.engine.device_backend import (
    ComputeBackend,
    ModelExecutionFailure,
    ModelForwardGeometry,
    ProjectionShape,
)
from kamerton_mojo.engine.model_backward_result import (
    ModelBackwardBuffers,
    ModelGradientBuffer,
)
from kamerton_mojo.engine.model_forward_cache import ModelForwardCache
from kamerton_mojo.engine.model_parameters import (
    ModelParameters,
    _block_parameter_name,
    _checked_extent,
)
from kamerton_mojo.engine.model_program.model_backward_program import (
    GraphBackwardPort,
    execute_graph_backward,
)


def _record_model_gradient[
    Backend: ComputeBackend
](
    mut gradients: List[ModelGradientBuffer[Backend]],
    canonical_name: String,
    dimensions: List[UInt64],
    var values: Backend.F32,
) raises:
    var expected: Int
    if len(dimensions) == 1:
        expected = Int(dimensions[0])
    elif len(dimensions) == 2:
        expected = _checked_extent(Int(dimensions[0]), Int(dimensions[1]))
    else:
        raise Error("model_backward:gradient_inventory_mismatch")
    if values.length() != expected:
        raise Error("model_backward:gradient_inventory_mismatch")
    for idx in range(len(gradients)):
        if gradients[idx].canonical_name == canonical_name:
            raise Error("model_backward:gradient_inventory_mismatch")
    gradients.append(
        ModelGradientBuffer[Backend](canonical_name, dimensions, values^)
    )


def _backward_project_step[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut status: Backend.I32,
    mut intermediates: List[Backend.Compute],
    mut parameter_gradients: List[ModelGradientBuffer[Backend]],
    mut input_buf: Backend.Compute,
    mut weight_buf: Backend.Compute,
    var grad_buf: Backend.Compute,
    canonical_name: String,
    shape: ProjectionShape,
) raises -> Backend.Compute:
    var in_grad = backend.alloc_compute(shape.batch * shape.input_width)
    var wt_grad = backend.alloc_f32(shape.output_width * shape.input_width)
    backend.project_backward(
        input_buf, weight_buf, grad_buf, in_grad, wt_grad, shape, status
    )
    intermediates.append(grad_buf^)
    _record_model_gradient(
        parameter_gradients,
        canonical_name,
        [UInt64(shape.output_width), UInt64(shape.input_width)],
        wt_grad^,
    )
    return in_grad^


def _backward_norm_step[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut status: Backend.I32,
    geometry: ModelForwardGeometry,
    mut intermediates: List[Backend.Compute],
    mut parameter_gradients: List[ModelGradientBuffer[Backend]],
    mut residual_stream: Backend.Compute,
    mut scale: Backend.Compute,
    mut inv_rms: Backend.F32,
    var norm_grad: Backend.Compute,
    scale_name: String,
) raises -> Backend.Compute:
    var res_grad = backend.alloc_compute(geometry.residual_count())
    var scale_grad = backend.alloc_f32(geometry.model_width)
    backend.rms_norm_backward(
        residual_stream,
        scale,
        norm_grad,
        inv_rms,
        res_grad,
        scale_grad,
        geometry.residual_dims(),
        status,
    )
    intermediates.append(norm_grad^)
    _record_model_gradient(
        parameter_gradients,
        scale_name,
        [UInt64(geometry.model_width)],
        scale_grad^,
    )
    return res_grad^


struct ModelBackwardPort[
    Backend: ComputeBackend,
    backend_origin: MutOrigin,
    params_origin: MutOrigin,
    cache_origin: MutOrigin,
    status_origin: MutOrigin,
](GraphBackwardPort, Movable):
    """Single GRAPH-001 reverse port parameterized over ComputeBackend."""

    var backend: Pointer[Self.Backend, Self.backend_origin]
    var parameters: Pointer[
        ModelParameters[Self.Backend.Compute], Self.params_origin
    ]
    var cache: Pointer[ModelForwardCache[Self.Backend], Self.cache_origin]
    var status: Pointer[Self.Backend.I32, Self.status_origin]
    var geometry: ModelForwardGeometry
    var parameter_gradients: List[ModelGradientBuffer[Self.Backend]]
    var intermediates: List[Self.Backend.Compute]
    var output_grad: Optional[Self.Backend.Compute]
    var normalized_grad: Optional[Self.Backend.Compute]
    var residual_grad: Optional[Self.Backend.Compute]
    var bypass_grad: Optional[Self.Backend.Compute]
    var gated_grad: Optional[Self.Backend.Compute]
    var up_grad: Optional[Self.Backend.Compute]
    var gate_grad: Optional[Self.Backend.Compute]
    var up_norm_grad: Optional[Self.Backend.Compute]
    var gate_norm_grad: Optional[Self.Backend.Compute]
    var block_norm_grad: Optional[Self.Backend.Compute]
    var input_grad: Optional[Self.Backend.Compute]

    def __init__(
        out self,
        backend: Pointer[Self.Backend, Self.backend_origin],
        parameters: Pointer[
            ModelParameters[Self.Backend.Compute], Self.params_origin
        ],
        cache: Pointer[ModelForwardCache[Self.Backend], Self.cache_origin],
        status: Pointer[Self.Backend.I32, Self.status_origin],
        geometry: ModelForwardGeometry,
        block_count: Int,
    ):
        self.backend = backend
        self.parameters = parameters
        self.cache = cache
        self.status = status
        self.geometry = geometry
        self.parameter_gradients = List[ModelGradientBuffer[Self.Backend]](
            capacity=4 * block_count + 4
        )
        self.intermediates = List[Self.Backend.Compute](
            capacity=10 * block_count + 6
        )
        self.output_grad = Optional[Self.Backend.Compute]()
        self.normalized_grad = Optional[Self.Backend.Compute]()
        self.residual_grad = Optional[Self.Backend.Compute]()
        self.bypass_grad = Optional[Self.Backend.Compute]()
        self.gated_grad = Optional[Self.Backend.Compute]()
        self.up_grad = Optional[Self.Backend.Compute]()
        self.gate_grad = Optional[Self.Backend.Compute]()
        self.up_norm_grad = Optional[Self.Backend.Compute]()
        self.gate_norm_grad = Optional[Self.Backend.Compute]()
        self.block_norm_grad = Optional[Self.Backend.Compute]()
        self.input_grad = Optional[Self.Backend.Compute]()

    def backward_loss(mut self) raises:
        var out_grad = self.backend[].alloc_compute(
            self.geometry.output_count()
        )
        var loss_id = self.cache[].loss_cache.loss_identity
        if loss_id == "mean_squared_error":
            self.backend[].mse_loss_backward(
                self.cache[].output,
                self.cache[].loss_cache.mse_target.value(),
                out_grad,
                self.geometry.output_count(),
                self.status[],
            )
        elif loss_id == "softmax_cross_entropy":
            self.backend[].cross_entropy_loss_backward(
                self.cache[].loss_cache.softmax_probability.value(),
                self.cache[].loss_cache.class_indices.value(),
                out_grad,
                self.geometry.output_dims(),
                self.status[],
            )
        else:
            raise Error("model_backward:unsupported_loss_identity:" + loss_id)
        self.output_grad = Optional(out_grad^)

    def _backward_output(mut self, include_bias: Bool) raises:
        var out_grad = self.output_grad.take()
        if include_bias:
            var bias_grad = self.backend[].alloc_f32(self.geometry.output_width)
            self.backend[].output_bias_backward(
                out_grad, bias_grad, self.geometry.output_dims(), self.status[]
            )
            _record_model_gradient(
                self.parameter_gradients,
                "output_projection.bias",
                [UInt64(self.geometry.output_width)],
                bias_grad^,
            )
        var norm_grad = _backward_project_step(
            self.backend[],
            self.status[],
            self.intermediates,
            self.parameter_gradients,
            self.cache[].final_normalization.normalized,
            self.parameters[].output_projection_weight,
            out_grad^,
            "output_projection.weight",
            self.geometry.output_proj_shape(),
        )
        self.normalized_grad = Optional(norm_grad^)

    def backward_output_biased(mut self) raises:
        self._backward_output(True)

    def backward_output_bias_free(mut self) raises:
        self._backward_output(False)

    def backward_final_normalization(mut self) raises:
        self.residual_grad = Optional(
            _backward_norm_step(
                self.backend[],
                self.status[],
                self.geometry,
                self.intermediates,
                self.parameter_gradients,
                self.cache[].final_normalization.residual_stream,
                self.parameters[].final_normalization_scale,
                self.cache[].final_normalization.inverse_rms,
                self.normalized_grad.take(),
                "final_normalization.normalization_scale",
            )
        )

    def backward_block_residual_and_down(mut self, block_index: Int) raises:
        var res_grad = self.residual_grad.take()
        var count = self.geometry.residual_count()
        var bypass = self.backend[].alloc_compute(count)
        var down_grad = self.backend[].alloc_compute(count)
        self.backend[].residual_backward(
            res_grad, bypass, down_grad, count, self.status[]
        )
        self.intermediates.append(res_grad^)
        self.bypass_grad = Optional(bypass^)
        self.gated_grad = Optional(
            _backward_project_step(
                self.backend[],
                self.status[],
                self.intermediates,
                self.parameter_gradients,
                self.cache[].blocks[block_index].gated_activation,
                self.parameters[].blocks[block_index].down_projection_weight,
                down_grad^,
                _block_parameter_name(
                    Int32(block_index), "down_projection.weight"
                ),
                self.geometry.down_proj_shape(),
            )
        )

    def backward_block_swiglu(mut self, block_index: Int) raises:
        var gated_grad = self.gated_grad.take()
        var count = self.geometry.intermediate_count()
        var up_grad = self.backend[].alloc_compute(count)
        var gate_grad = self.backend[].alloc_compute(count)
        self.backend[].swiglu_backward(
            self.cache[].blocks[block_index].up_projection,
            self.cache[].blocks[block_index].gate_projection,
            gated_grad,
            up_grad,
            gate_grad,
            count,
            self.status[],
        )
        self.intermediates.append(gated_grad^)
        self.up_grad = Optional(up_grad^)
        self.gate_grad = Optional(gate_grad^)

    def backward_block_up_projection(mut self, block_index: Int) raises:
        var name = _block_parameter_name(
            Int32(block_index), "up_projection.weight"
        )
        self.up_norm_grad = Optional(
            _backward_project_step(
                self.backend[],
                self.status[],
                self.intermediates,
                self.parameter_gradients,
                self.cache[].blocks[block_index].normalization.normalized,
                self.parameters[].blocks[block_index].up_projection_weight,
                self.up_grad.take(),
                name,
                self.geometry.up_proj_shape(),
            )
        )

    def backward_block_gate_projection(mut self, block_index: Int) raises:
        var name = _block_parameter_name(
            Int32(block_index), "gate_projection.weight"
        )
        self.gate_norm_grad = Optional(
            _backward_project_step(
                self.backend[],
                self.status[],
                self.intermediates,
                self.parameter_gradients,
                self.cache[].blocks[block_index].normalization.normalized,
                self.parameters[].blocks[block_index].gate_projection_weight,
                self.gate_grad.take(),
                name,
                self.geometry.up_proj_shape(),
            )
        )

    def backward_block_sum_branches(mut self, block_index: Int) raises:
        _ = block_index
        var up_norm = self.up_norm_grad.take()
        var gate_norm = self.gate_norm_grad.take()
        var count = self.geometry.residual_count()
        var summed = self.backend[].alloc_compute(count)
        self.backend[].add_gradients(
            up_norm, gate_norm, summed, count, self.status[]
        )
        self.intermediates.append(up_norm^)
        self.intermediates.append(gate_norm^)
        self.block_norm_grad = Optional(summed^)

    def backward_block_normalization_and_bypass(
        mut self, block_index: Int
    ) raises:
        var norm_in = _backward_norm_step(
            self.backend[],
            self.status[],
            self.geometry,
            self.intermediates,
            self.parameter_gradients,
            self.cache[].blocks[block_index].normalization.residual_stream,
            self.parameters[].blocks[block_index].normalization_scale,
            self.cache[].blocks[block_index].normalization.inverse_rms,
            self.block_norm_grad.take(),
            _block_parameter_name(Int32(block_index), "normalization_scale"),
        )
        var bypass = self.bypass_grad.take()
        var count = self.geometry.residual_count()
        var next_res = self.backend[].alloc_compute(count)
        self.backend[].add_gradients(
            bypass, norm_in, next_res, count, self.status[]
        )
        self.intermediates.append(bypass^)
        self.intermediates.append(norm_in^)
        self.residual_grad = Optional(next_res^)

    def backward_input_projection(mut self) raises:
        self.input_grad = Optional(
            _backward_project_step(
                self.backend[],
                self.status[],
                self.intermediates,
                self.parameter_gradients,
                self.cache[].input_compute,
                self.parameters[].input_projection_weight,
                self.residual_grad.take(),
                "input_projection.weight",
                self.geometry.input_proj_shape(),
            )
        )

    def into_buffers(deinit self) -> ModelBackwardBuffers[Self.Backend]:
        return ModelBackwardBuffers[Self.Backend](
            self.input_grad.take(),
            self.parameter_gradients^,
            self.intermediates^,
        )


def execute_model_backward_buffers[
    Backend: ComputeBackend
](
    mut backend: Backend,
    model: ModelConfiguration,
    geometry: ModelForwardGeometry,
    mut parameters: ModelParameters[Backend.Compute],
    mut cache: ModelForwardCache[Backend],
    mut status: Backend.I32,
) raises ModelExecutionFailure -> ModelBackwardBuffers[Backend]:
    """Run GRAPH-001 reverse on device buffers without downloading gradients."""
    var block_count = Int(model.block_count())
    var port = ModelBackwardPort[Backend](
        Pointer(to=backend),
        Pointer(to=parameters),
        Pointer(to=cache),
        Pointer(to=status),
        geometry,
        block_count,
    )
    try:
        backend.reset_status(status)
        execute_graph_backward(port, block_count, model.output_bias())
    except error:
        raise ModelExecutionFailure.execution(String(error))
    return port^.into_buffers()
