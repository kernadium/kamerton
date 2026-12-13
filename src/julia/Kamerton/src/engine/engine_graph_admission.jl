# Shared graph source admission; CPU BLAS and traced execution bodies remain private.

function _require_graph_input(
    model::ModelConfiguration,
    workload::WorkloadConfiguration,
    input::TensorView,
)
    input.rank == UInt8(2) ||
        throw(OperatorError(:rank_mismatch, "graph input must be rank two"))
    input.shape_dimensions == (workload.batch_size, model.input_width) || throw(
        OperatorError(
            :dimension_mismatch,
            "graph input shape does not match the model configuration",
        ),
    )
    input isa TensorView{Float32,2} || throw(
        OperatorError(
            :unsupported_source_dtype,
            "graph input must use fp32 source storage",
        ),
    )
    return input
end

function _require_graph_mse_target(model, workload, target)
    target.rank == UInt8(2) || throw(
        OperatorError(:rank_mismatch, "graph mean-squared-error target must be rank two"),
    )
    target.shape_dimensions == (workload.batch_size, model.output_width) || throw(
        OperatorError(
            :shape_mismatch,
            "graph mean-squared-error target shape does not match the configuration",
        ),
    )
    target isa TensorView{Float32,2} || throw(
        OperatorError(
            :unsupported_source_dtype,
            "graph mean-squared-error target must use fp32 source storage",
        ),
    )
    _require_tensor_view_storage_current(target)
    for logical_index in _row_major_logical_indices(target.shape_dimensions)
        _require_finite(target[logical_index...])
    end
    return target
end

function _require_graph_target(
    model::ModelConfiguration,
    workload::WorkloadConfiguration,
    target::TensorView,
)
    workload.loss_identity === nothing &&
        throw(EngineError(:missing_loss, "backward requires a loss workload"))
    if workload.loss_identity === :mean_squared_error
        return _require_graph_mse_target(model, workload, target)
    end
    target.rank == UInt8(1) || throw(
        OperatorError(
            :rank_mismatch,
            "graph softmax-cross-entropy target must be rank one",
        ),
    )
    target isa TensorView{UInt32,1} && target.shape_dimensions == (workload.batch_size,) ||
        throw(
            OperatorError(
                :dimension_mismatch,
                "graph class-index target does not match the configured batch and dtype",
            ),
        )
    _require_tensor_view_storage_current(target)
    for batch_index in axes(target, 1)
        UInt64(target[batch_index]) < model.output_width || throw(
            OperatorError(
                :class_index_out_of_range,
                "graph class index is outside the configured output width",
            ),
        )
    end
    return target
end
