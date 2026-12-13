function _load_prediction end
function _load_training end

"""Load one model's prepared prediction resources; no process-wide prediction cache exists.

The returned owner is reusable for any number of actual `predict!` calls. Changing
weights, compute format or device requires a new owner; training trajectories
already rebuild their compute generation after each optimizer update.
"""
function load_prediction(configuration::ConfigurationRecord, parameters::ParameterRegistry)
    workload = configuration.workload_configuration
    workload isa WorkloadConfiguration && workload.loss_identity === nothing || throw(
        EngineError(
            :invalid_forward_request,
            "loaded prediction requires a loss-free workload",
        ),
    )
    configuration.optimizer_configuration === nothing || throw(
        EngineError(
            :invalid_forward_request,
            "loaded prediction does not own optimizer state",
        ),
    )
    _require_graph_parameter_inventory(configuration.model_configuration, parameters)
    return _load_prediction(
        Val(Symbol(configuration.execution_configuration.engine_id)),
        configuration,
        parameters,
    )
end

function _load_prediction(::Val, configuration, parameters)
    throw(CapabilityRefused("resident_prediction_route_not_implemented"))
end

"""Run and complete a fresh forward on a loaded prediction owner, never a saved output."""
function predict! end

"""Identity of the numerical resources retained by a loaded prediction owner."""
function _prediction_prepared_identity end

"""Load a complete training state once for repeated `train_step!` calls.

Concrete engines retain their existing resident graph/optimizer owner; this is
its application-library doorway, independent of the ordinary command runner.
"""
function load_training(
    configuration::ConfigurationRecord,
    parameters::ParameterRegistry,
    state,
    initialization::InitializationRecord;
    last_reset_event = nothing,
)
    return _load_training(
        Val(Symbol(configuration.execution_configuration.engine_id)),
        configuration,
        parameters,
        state,
        initialization;
        last_reset_event,
    )
end

function _load_training(
    ::Val,
    configuration,
    parameters,
    state,
    initialization;
    last_reset_event,
)
    throw(CapabilityRefused("resident_training_route_not_implemented"))
end

"""Advance the loaded training owner once using a fresh batch and explicit freeze selection."""
function train_step! end

"""
Resident prediction owner unified across CPU BLAS/host and compiled Reactant backends.

CPU backends retain pre-quantized weights and a fixed-size workspace reused in-place on
every `compute_predict!` call (allocating only the returned output matrix). Compiled
backends retain resident device parameters and a single pre-compiled executable.
"""
mutable struct ComputePredictionOwner{
    Backend<:AbstractComputeBackend,
    T<:_COMPUTE_SCALAR,
    Params,
    Workspace,
    Executable,
}
    backend::Backend
    configuration::ConfigurationRecord
    workload::WorkloadConfiguration
    params::Params
    workspace::Workspace
    executable::Executable
    rms_epsilon::Float32
    completed_count::UInt64
    operation_lock::ReentrantLock
end

_prediction_prepared_identity(owner::ComputePredictionOwner) = owner.params

predict!(owner::ComputePredictionOwner, input) = compute_predict!(owner, input)

function _compute_prediction_scalar_type(configuration::ConfigurationRecord)
    dtype = configuration.execution_configuration.compute_dtype
    dtype === :bf16 && return Core.BFloat16
    dtype === :fp32 && return Float32
    throw(CapabilityRefused("compute_prediction_compute_dtype_unsupported"))
end

function _compute_prediction_kernel(
    backend::AbstractComputeBackend,
    params,
    input::AbstractMatrix,
    rms_epsilon::Float32,
)
    # Prediction owners validate all parameters finite at load time and never mutate weights.
    inputs_ok = compute_all_finite(input)
    fwd = compute_graph_forward(backend, params, input, rms_epsilon)
    out_ok = compute_all_finite(fwd.output)
    sub_ok = _compute_prediction_subnormal_status(backend, fwd.output)
    return fwd.output, inputs_ok & out_ok, sub_ok
end

function _require_compute_status(
    backend,
    finite_ok,
    subnormal_ok;
    finite_code::Symbol = :nonfinite_forward_output,
    finite_message::String = "prediction produced a non-finite output or loss",
)
    Bool(backend_to_host(backend, finite_ok)) ||
        throw(DataTypeError(finite_code, finite_message))
    Bool(backend_to_host(backend, subnormal_ok)) ||
        throw(CapabilityRefused("reactant_subnormal_semantics_unavailable"))
    return nothing
end

function _compute_admit_prediction_load(
    configuration::ConfigurationRecord,
    parameters::AbstractParameterRegistry,
)
    workload = configuration.workload_configuration
    workload isa WorkloadConfiguration && workload.loss_identity === nothing || throw(
        EngineError(
            :invalid_forward_request,
            "loaded prediction requires a loss-free workload",
        ),
    )
    configuration.optimizer_configuration === nothing || throw(
        EngineError(
            :invalid_forward_request,
            "loaded prediction does not own optimizer state",
        ),
    )
    _require_graph_parameter_inventory(configuration.model_configuration, parameters)
    T = _compute_prediction_scalar_type(configuration)
    host_params =
        compute_parameters_from_registry(configuration.model_configuration, parameters)
    _compute_model_params_all_finite(host_params) || throw(
        DataTypeError(
            :nonfinite_parameter,
            "prediction parameters contain a non-finite value",
        ),
    )
    return workload, T, host_params
end

function _compute_load_workspace_prediction(
    backend::AbstractComputeBackend,
    configuration::ConfigurationRecord,
    workload::WorkloadConfiguration,
    ::Type{T},
    ::Type{W},
    host_params,
    rms_epsilon::Float32,
    widened::Bool,
) where {T<:_COMPUTE_SCALAR,W<:_COMPUTE_SCALAR}
    weights = _compute_prediction_weights(T, W, host_params)
    workspace = _compute_prediction_workspace(
        configuration.model_configuration,
        workload,
        T,
        widened,
    )
    return ComputePredictionOwner{
        typeof(backend),
        T,
        typeof(weights),
        typeof(workspace),
        typeof(_compute_workspace_forward!),
    }(
        backend,
        configuration,
        workload,
        weights,
        workspace,
        _compute_workspace_forward!,
        rms_epsilon,
        UInt64(0),
        ReentrantLock(),
    )
end

"""
Load model weights ONCE onto `backend` to create a resident `ComputePredictionOwner`.

Preallocates reusable scratch buffers on CPU BLAS backends and pre-compiles a single
prediction executable on compiled backends before any `compute_predict!` call.
"""
function compute_load_prediction(
    backend::AbstractComputeBackend,
    configuration::ConfigurationRecord,
    parameters::AbstractParameterRegistry,
)
    workload, T, host_params = _compute_admit_prediction_load(configuration, parameters)
    model = configuration.model_configuration
    rms_epsilon = Float32(model.rms_epsilon)
    if backend_uses_prediction_workspace(backend)
        if T === Core.BFloat16 && !backend_prefers_widened_prediction_weights(backend)
            return _compute_load_workspace_prediction(
                backend,
                configuration,
                workload,
                Core.BFloat16,
                Core.BFloat16,
                host_params,
                rms_epsilon,
                false,
            )
        end
        return _compute_load_workspace_prediction(
            backend,
            configuration,
            workload,
            T,
            Float32,
            host_params,
            rms_epsilon,
            T === Core.BFloat16,
        )
    end
    prepared_host =
        T === Core.BFloat16 ?
        _map_compute_parameters(arr -> compute_cast(Core.BFloat16, arr), host_params) :
        host_params
    _compute_model_params_all_finite(prepared_host) || throw(
        DataTypeError(
            :nonfinite_parameter,
            "prediction parameters overflowed compute dtype to a non-finite value",
        ),
    )
    placed = compute_place_parameters(backend, prepared_host)
    batch, in_w = _native_dimensions(
        (workload.batch_size, model.input_width),
        "compute prediction prototype",
    )
    proto_host =
        T === Float32 ? zeros(Float32, batch, in_w) :
        compute_cast(Core.BFloat16, zeros(Float32, batch, in_w))
    proto_d = backend_array(backend, proto_host)
    executable = backend_execution_scope(backend) do
        backend_prepare_step(
            backend,
            _compute_prediction_kernel,
            backend,
            placed,
            proto_d,
            rms_epsilon,
        )
    end
    return ComputePredictionOwner{
        typeof(backend),
        T,
        typeof(placed),
        Nothing,
        typeof(executable),
    }(
        backend,
        configuration,
        workload,
        placed,
        nothing,
        executable,
        rms_epsilon,
        UInt64(0),
        ReentrantLock(),
    )
end

function _compute_copy_prediction_input!(
    dst::Matrix{T},
    model::ModelConfiguration,
    workload::WorkloadConfiguration,
    input::TensorView,
) where {T<:_COMPUTE_SCALAR}
    checked = _require_graph_input(model, workload, input)::TensorView{Float32,2}
    _require_tensor_view_storage_current(checked)
    _checked_process_extent(
        checked.shape_dimensions,
        checked.strides_elements,
        checked.storage_offset_elements,
        OperatorError(
            :extent_overflow,
            "graph input storage address exceeds this Julia process",
        ),
    )
    rows, cols = size(dst)
    @inbounds for col = 1:cols, row = 1:rows
        value = _read_prevalidated_tensor_element(checked, row, col)
        _require_finite(value)
        dst[row, col] = compute_cast_scalar(T, value)
    end
    return dst
end

function _compute_copy_prediction_input!(
    dst::Matrix{T},
    model::ModelConfiguration,
    workload::WorkloadConfiguration,
    input::AbstractMatrix,
) where {T<:_COMPUTE_SCALAR}
    eltype(input) === T || throw(
        OperatorError(
            :unsupported_source_dtype,
            "prediction input element type disagrees with owner compute dtype",
        ),
    )
    expected = (Int(workload.batch_size), Int(model.input_width))
    size(input) == expected || throw(
        OperatorError(:invalid_shape, "prediction input shape disagrees with workload"),
    )
    compute_all_finite(input) ||
        throw(DataTypeError(:nonfinite_forward_input, "prediction input is non-finite"))
    copyto!(dst, input)
    return dst
end

"""
Execute one forward prediction on a loaded `ComputePredictionOwner`.

Never aliases scratch workspace or earlier outputs, validates input/output finiteness
and backend subnormal status, and advances `owner.completed_count` only on success.
"""
function compute_predict!(owner::ComputePredictionOwner{Backend,T}, input) where {Backend,T}
    return lock(owner.operation_lock) do
        model = owner.configuration.model_configuration
        workload = owner.workload
        if owner.workspace !== nothing
            _compute_copy_prediction_input!(
                owner.workspace.compute_input,
                model,
                workload,
                input,
            )
            output = owner.executable(
                owner.backend,
                owner.params,
                owner.workspace,
                owner.rms_epsilon,
            )
            compute_all_finite(output) || throw(
                DataTypeError(
                    :nonfinite_forward_output,
                    "prediction produced a non-finite output",
                ),
            )
            owner.completed_count = Base.checked_add(owner.completed_count, UInt64(1))
            return output
        end
        host_input = Matrix{T}(undef, Int(workload.batch_size), Int(model.input_width))
        _compute_copy_prediction_input!(host_input, model, workload, input)
        placed_input = backend_array(owner.backend, host_input)
        output, finite_ok, subnormal_ok = backend_execution_scope(owner.backend) do
            owner.executable(owner.backend, owner.params, placed_input, owner.rms_epsilon)
        end
        _require_compute_status(owner.backend, finite_ok, subnormal_ok)
        owner.completed_count = Base.checked_add(owner.completed_count, UInt64(1))
        return output
    end
end
