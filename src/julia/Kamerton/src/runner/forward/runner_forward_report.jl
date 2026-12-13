function _runner_forward_artifact_document(reference::RunnerArtifactReference)
    return Dict{String,Any}(
        "name" => reference.name,
        "contract_id" => reference.contract_id,
        "media_type" => reference.media_type,
        "path" => reference.path,
        "byte_count" => string(reference.byte_count),
        "sha256" => reference.sha256,
    )
end

function _runner_forward_result(
    request::RunnerRequest,
    exit_code::Int,
    outputs::Tuple,
    error;
    snapshots::Vector{Any} = Any[],
)
    return _runner_operation_result(request, exit_code, outputs; error, snapshots)
end

"""Serialize one report envelope without conflating operation-specific evidence or refusal."""
function _runner_operation_result(
    request::RunnerRequest,
    exit_code::Int,
    outputs::Tuple;
    error = nothing,
    refusal = nothing,
    capabilities = nothing,
    snapshots::Vector{Any} = Any[],
    train_steps::Vector{Any} = Any[],
    update_evidence = nothing,
    source_state_configuration_sha256 = nothing,
)
    # The admitted request already contains the exact execution object; preserve all
    # twelve fields without normalization or a fabricated capability identity.
    execution =
        Dict(_parse_json(_runner_bytes(request.canonical_json)).members)["requested_execution"]
    report = Dict{String,Any}(
        "contract_id" => _RUNNER_PROTOCOL_CONTRACT_ID,
        "request_id" => request.request_id,
        "request_sha256" => request.sha256,
        "verb" => request.verb,
        "status" => _runner_status_for_exit(exit_code),
        "exit_code" => exit_code,
        "requested_execution" => execution,
        "resolved_execution" => execution,
        "inputs" =>
            [_runner_forward_artifact_document(input) for input in request.inputs],
        "outputs" =>
            [_runner_forward_artifact_document(output.reference) for output in outputs],
        "refusal" => refusal,
        "error" => error,
        "capabilities" => capabilities,
        "provenance" => Dict{String,Any}(
            "snapshots" => snapshots,
            "train_steps" => train_steps,
            "selftest" => nothing,
            "update_evidence" => update_evidence,
            "source_state_configuration_sha256" => source_state_configuration_sha256,
        ),
    )
    return RunnerExecutionResult(exit_code, _canonical_json(report), outputs)
end

"""Called only from an entry's catch: preserve native rethrow or emit one typed terminal."""
function _runner_entry_error(error, operation::String)
    error isa Union{
        RunnerError,
        ConfigurationError,
        DataTypeError,
        TensorPackFormatError,
        TensorPackResourceError,
        OperatorError,
        EngineError,
        SystemError,
        Base.IOError,
    } || rethrow()
    # Programming errors retain their original native exception; no protocol
    # report or observed-capability refusal is manufactured at this boundary.
    code, _ = _runner_operation_error_class(error, operation)
    showerror(stderr, error)
    println(stderr)
    return code
end

"""Map one typed failure to its exit class; value, artifact and execution reasons name the operation."""
function _runner_operation_error_class(error, operation::String)
    error isa ConfigurationError && return (2, "invalid_configuration")
    if error isa DataTypeError
        error.code in (
            :non_finite,
            :nonfinite_parameter,
            :nonfinite_forward_input,
            :nonfinite_forward_target,
            :nonfinite_forward_output,
            :nonfinite_activation_cache,
            :nonfinite_backward_output,
        ) && return (3, "non_finite")
        return (1, "$(operation)_execution_failed")
    elseif error isa
           Union{TensorPackFormatError,TensorPackResourceError,SystemError,Base.IOError}
        return (4, "invalid_$(operation)_artifact")
    elseif error isa RunnerError
        return _runner_protocol_failure_class(error, operation)
    elseif error isa OperatorError
        return _runner_operator_failure_class(error, operation)
    elseif error isa EngineError
        return _runner_engine_failure_class(error, operation)
    end
    throw(error)
end

function _runner_failure_result(request::RunnerRequest, error, (code, reason))
    record =
        Dict{String,Any}("reason_code" => reason, "message" => sprint(showerror, error))
    reason == "operation_not_implemented" &&
        (record["reached_route"] = _runner_reached_route(request))
    return _runner_forward_result(request, code, (), record)
end

_runner_forward_failure(request::RunnerRequest, error) =
    _runner_operation_failure(request, error, "forward")
_runner_operation_failure(request::RunnerRequest, error, operation::String) =
    _runner_failure_result(request, error, _runner_operation_error_class(error, operation))

function _runner_protocol_failure_class(error, operation)
    error.code === :fp16_not_in_training_recipe && return (2, "fp16_not_in_training_recipe")
    error.code === :operation_not_implemented && return (1, "operation_not_implemented")
    error.code in (:invalid_request, :invalid_tensor_value, :producer_binding_mismatch) &&
        return (2, "invalid_$(operation)_value")
    error.code in (:invalid_producer_report, :invalid_cache_encoding) &&
        return (4, "invalid_$(operation)_artifact")
    error.code in (
        :input_digest_mismatch,
        :output_commit_failed,
        :writer_contract_violation,
        :path_escape,
        :invalid_phase_authority,
    ) && return (4, "invalid_$(operation)_artifact")
    return (1, "$(operation)_execution_failed")
end

function _runner_operator_failure_class(error, operation)
    error.code in (
        :rank_mismatch,
        :shape_mismatch,
        :dimension_mismatch,
        :shared_dimension_mismatch,
        :unsupported_source_dtype,
        :unsupported_view_or_dtype,
        :class_index_out_of_range,
        :invalid_epsilon,
    ) && return (2, "invalid_$(operation)_value")
    error.code in (:nonfinite_input, :nonfinite_result) && return (3, "non_finite")
    # Existing resource treatment is intentionally unchanged pending its separate decision.
    error.code in (:extent_overflow, :element_count_overflow) &&
        return (4, "invalid_$(operation)_artifact")
    return (1, "$(operation)_execution_failed")
end

function _runner_engine_failure_class(error, operation)
    error.code in (
        :parameter_inventory_mismatch,
        :missing_loss,
        :invalid_batch_identity,
        :invalid_forward_request,
    ) && return (2, "invalid_$(operation)_value")
    error.code in
    (:state_byte_count_mismatch, :invalid_state_artifact, :state_resource_overflow) &&
        return (4, "invalid_$(operation)_artifact")
    return (1, "$(operation)_execution_failed")
end
