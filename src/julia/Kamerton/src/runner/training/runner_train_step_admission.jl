"""
The largest lawful byte count of one optimizer-verb JSON, state or gradient input, or `nothing` for the
graph roles. Contract: OPT-STATE-001 caps the descriptor at 1404 bytes, caps the reset ledger at the
member bound, and derives the state TensorPack resource budget from the model shape and optimizer
variant. Derived: a freeze selection lists at most every cohort ordinal once, each at most 20 digits
plus two quotes and a comma, inside 29 bytes of fixed text; a gradient snapshot has exactly the
parameter pack's FP32 records; an initialization record, a producer report and a reset event are
protocol JSON from a producer request, bounded like the request itself.
"""
function _runner_optimizer_source_bound(configuration::ConfigurationRecord, role::String)
    role == "optimizer_state" && return 1404
    role == "neuron_reset_ledger" && return _OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT
    role == "optimizer_state_tensorpack" &&
        return _runner_optimizer_state_tensorpack_bound(configuration)
    role == "freeze_selection" &&
        return 29 + 23 * big(_optimizer_cohort_count(configuration.model_configuration))
    role == "gradient_snapshot" && return _engine_state_resource_budget(
        plan_parameter_shapes(configuration.model_configuration),
    ).maximum_file_byte_count
    # Derived: a reset selection lists at most every block-intermediate coordinate once, each at most two
    # 20-digit decimals inside 42 bytes of fixed text plus a comma, inside 27 bytes of wrapper.
    role == "reset_selection" && return 27 +
           83 *
           big(configuration.model_configuration.block_count) *
           big(configuration.model_configuration.intermediate_width)
    role in (
        "initialization_record",
        "gradient_snapshot_report",
        "activation_cache_report",
        "parameter_state_report",
        "last_reset_event",
    ) && return _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT
    return nothing
end

function _runner_optimizer_state_tensorpack_bound(configuration::ConfigurationRecord)
    model = configuration.model_configuration
    optimizer = configuration.optimizer_configuration
    optimizer isa OptimizerConfiguration &&
        return _optimizer_state_budget(model, optimizer.optimizer_variant).maximum_file_byte_count
    return max(
        _optimizer_state_budget(model, :adamw32).maximum_file_byte_count,
        _optimizer_state_budget(model, :hybrid_blockwise_adamw8bit).maximum_file_byte_count,
    )
end

function _runner_train_step_configuration(request::RunnerRequest)
    request.verb == "train-step" ||
        _runner_forward_not_implemented("only ordinary train-step is routed here")
    return _runner_graph_configuration(request)
end

function _runner_require_identity(artifact, expected, role::String)
    (artifact.contract_id, artifact.media_type) == expected || throw(
        ConfigurationError("train-step $role declares another contract or media type"),
    )
    return nothing
end

function _runner_admit_train_step(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
)
    configuration.optimizer_configuration isa OptimizerConfiguration ||
        throw(ConfigurationError("train-step requires a training configuration"))
    workload = configuration.workload_configuration
    workload isa WorkloadConfiguration && workload.loss_identity !== nothing ||
        throw(ConfigurationError("train-step requires a nonnull workload and loss"))
    inputs = _runner_require_verb_input_roles(
        request,
        _RUNNER_TRAIN_STEP_INPUTS,
        _RUNNER_TRAIN_STEP_OPTIONAL_INPUTS,
        "train-step",
    )
    outputs = _runner_require_verb_output_roles(
        request,
        _RUNNER_TRAIN_STEP_OUTPUTS,
        "train-step";
        optional_tensorpack = ("diagnostic_capture",),
    )
    ("diagnostic_capture_selection" in inputs) == ("diagnostic_capture" in outputs) ||
        throw(ConfigurationError("diagnostic capture selection and output must be paired"))
    "diagnostic_capture_selection" in inputs && _runner_forward_not_implemented(
        "train-step diagnostic-capture variants are not activated",
    )
    _runner_admit_train_step_execution(executor, configuration.execution_configuration)
    return configuration
end



# Candidate wiring reuses the tested resident port without registering an engine.


function _runner_require_verb_input_roles(
    request,
    mandatory_roles,
    optional_roles,
    operation::String,
)
    mandatory = Dict(mandatory_roles)
    for input in request.inputs
        if haskey(mandatory, input.name)
            _runner_require_identity(input, mandatory[input.name], "input $(input.name)")
        elseif input.name in optional_roles
            _runner_require_protocol_json(input; operation)
        else
            throw(ConfigurationError("$operation input role is unknown"))
        end
    end
    inputs = Set(input.name for input in request.inputs)
    issubset(keys(mandatory), inputs) ||
        throw(ConfigurationError("$operation input roles are incomplete"))
    return inputs
end

function _runner_require_verb_output_roles(
    request,
    produced_roles,
    operation::String;
    optional_tensorpack = (),
)
    produced = Dict(produced_roles)
    for output in request.expected_outputs
        if haskey(produced, output.name)
            _runner_require_identity(output, produced[output.name], "output $(output.name)")
        elseif output.name in optional_tensorpack
            _runner_require_tensorpack(output; operation)
        else
            throw(ConfigurationError("$operation output role is unknown"))
        end
    end
    outputs = Set(output.name for output in request.expected_outputs)
    issubset(keys(produced), outputs) ||
        throw(ConfigurationError("$operation output roles are incomplete"))
    return outputs
end

"""
Private owner-held staged batch entry storing placed execution arrays alongside their
authenticated canonical source SHA-256 digests and configuration metadata.
"""
struct _ComputeStagedBatchEntry{InArr<:AbstractMatrix,TgtArr<:AbstractMatrix}
    input::InArr
    target::TgtArr
    input_sha256::String
    target_sha256::String
    compute_dtype::Symbol
    loss_identity::Symbol

    function _ComputeStagedBatchEntry(
        input::InArr,
        target::TgtArr,
        input_sha256::String,
        target_sha256::String,
        compute_dtype::Symbol,
        loss_identity::Symbol,
        ::Val{:owned},
    ) where {InArr<:AbstractMatrix,TgtArr<:AbstractMatrix}
        return new{InArr,TgtArr}(
            input,
            target,
            input_sha256,
            target_sha256,
            compute_dtype,
            loss_identity,
        )
    end
end

"""
Immutable, owner-bound opaque handle referencing a configuration-validated batch staged
privately inside a `ComputeTrainOwner` by `compute_place_training_batch`. Exposes only
owner/slot identity and authenticated canonical source SHA-256 digests, never writable
device or host backing arrays.
"""
struct ComputeStagedBatchSlot
    owner_id::UInt64
    slot_index::Int
    input_sha256::String
    target_sha256::String

    function ComputeStagedBatchSlot(
        owner_id::UInt64,
        slot_index::Int,
        input_sha256::String,
        target_sha256::String,
        ::Val{:owned},
    )
        return new(owner_id, slot_index, input_sha256, target_sha256)
    end
end

function _compute_require_sha256(value, label::String)
    value isa AbstractString && _is_sha256(String(value)) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "$label requires an authenticated SHA-256",
        ),
    )
    return String(value)
end

function _compute_extract_batch_identity(entry, slot::Int)
    hasproperty(entry, :input_sha256) && hasproperty(entry, :target_sha256) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "batch $slot identity requires both input_sha256 and target_sha256",
        ),
    )
    return (;
        input_sha256 = _compute_require_sha256(
            getproperty(entry, :input_sha256),
            "batch $slot input_sha256",
        ),
        target_sha256 = _compute_require_sha256(
            getproperty(entry, :target_sha256),
            "batch $slot target_sha256",
        ),
    )
end

function _compute_expected_batch_types(configuration::ConfigurationRecord)
    workload = _compute_require_training_workload(configuration)
    dtype = configuration.execution_configuration.compute_dtype
    in_eltype = if dtype === :bf16
        Core.BFloat16
    elseif dtype === :fp32
        Float32
    else
        throw(CapabilityRefused("compute_training_compute_dtype_unsupported"))
    end
    tgt_eltype = workload.loss_identity === :mean_squared_error ? in_eltype : Float32
    return (; workload, dtype, in_eltype, tgt_eltype)
end

function _compute_validate_staged_batch_fields(
    configuration::ConfigurationRecord,
    input,
    target,
    input_sha256,
    target_sha256,
    compute_dtype,
    loss_identity,
    slot::Int,
)
    model = configuration.model_configuration
    exp = _compute_expected_batch_types(configuration)
    types_ok =
        compute_dtype === exp.dtype &&
        eltype(input) === exp.in_eltype &&
        loss_identity === exp.workload.loss_identity &&
        eltype(target) === exp.tgt_eltype
    shapes_ok =
        size(input) == (Int(exp.workload.batch_size), Int(model.input_width)) &&
        size(target) == (Int(exp.workload.batch_size), Int(model.output_width))
    types_ok && shapes_ok || throw(
        OptimizerError(
            :configuration_mismatch,
            "batch $slot element type or shape disagrees with owner configuration",
        ),
    )
    return (;
        input_sha256 = _compute_require_sha256(input_sha256, "batch $slot input_sha256"),
        target_sha256 = _compute_require_sha256(target_sha256, "batch $slot target_sha256"),
    )
end

function _compute_validate_batch_against_configuration(
    configuration::ConfigurationRecord,
    batch,
    slot::Int,
)
    batch isa _ComputeStagedBatchEntry || throw(
        OptimizerError(
            :invalid_phase_authority,
            "batch $slot must be an owner-staged training batch",
        ),
    )
    return _compute_validate_staged_batch_fields(
        configuration,
        batch.input,
        batch.target,
        batch.input_sha256,
        batch.target_sha256,
        batch.compute_dtype,
        batch.loss_identity,
        slot,
    )
end

function _compute_resolve_staged_batch(owner, batch, slot::Int)
    batch isa ComputeStagedBatchSlot || throw(
        OptimizerError(
            :invalid_phase_authority,
            "batch $slot must be an owner-bound ComputeStagedBatchSlot",
        ),
    )
    batch.owner_id === owner.owner_id || throw(
        OptimizerError(
            :invalid_phase_authority,
            "batch $slot belongs to a different training owner or backend",
        ),
    )
    staged_batches = owner._staged_batches
    1 <= batch.slot_index <= length(staged_batches) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "batch $slot references an unknown owner batch slot",
        ),
    )
    entry = staged_batches[batch.slot_index]
    entry.input_sha256 == batch.input_sha256 &&
    entry.target_sha256 == batch.target_sha256 || throw(
        OptimizerError(
            :invalid_phase_authority,
            "batch $slot handle digests disagree with owner staged batch",
        ),
    )
    id_pair =
        _compute_validate_batch_against_configuration(owner.configuration, entry, slot)
    return entry, id_pair
end

function _compute_validate_run_batches(owner, batches, batch_identities)
    n = length(batches)
    resolved = [_compute_resolve_staged_batch(owner, batches[idx], idx) for idx = 1:n]
    entries = Tuple(first(pair) for pair in resolved)
    staged = [last(pair) for pair in resolved]
    batch_identities === nothing && return entries, staged
    length(batch_identities) == n ||
        throw(ConfigurationError("batch_identities length must match batches length"))
    for idx = 1:n
        _compute_extract_batch_identity(batch_identities[idx], idx) == staged[idx] || throw(
            OptimizerError(
                :invalid_phase_authority,
                "batch $idx identity disagrees with staged batch digest",
            ),
        )
    end
    return entries, staged
end

function _compute_matrix_from_tensor_view(
    view::TensorView{Float32,2},
    ::Type{T},
) where {T<:Union{Float32,Core.BFloat16}}
    rows, cols = Int(view.shape_dimensions[1]), Int(view.shape_dimensions[2])
    return T[compute_cast_scalar(T, view[r, c]) for r = 1:rows, c = 1:cols]
end

function _compute_target_matrix_from_tensor_view(
    model::ModelConfiguration,
    workload::WorkloadConfiguration,
    target::TensorView,
    ::Type{T},
) where {T<:Union{Float32,Core.BFloat16}}
    if workload.loss_identity === :mean_squared_error && target isa TensorView{Float32,2}
        return _compute_matrix_from_tensor_view(target, T)
    elseif workload.loss_identity === :softmax_cross_entropy &&
           target isa TensorView{UInt32,1}
        rows, cols = Int(workload.batch_size), Int(model.output_width)
        onehot = zeros(Float32, rows, cols)
        for row = 1:rows
            onehot[row, Int(target[row])+1] = 1.0f0
        end
        return onehot
    end
    throw(OperatorError(:unsupported_source_dtype, "target source does not match workload"))
end

function _compute_snapshot_tensor_view(view::TensorView{Float32,2})
    rows, cols = Int(view.shape_dimensions[1]), Int(view.shape_dimensions[2])
    values = Vector{Float32}(undef, rows * cols)
    idx = 0
    for r = 1:rows, c = 1:cols
        idx += 1
        values[idx] = view[r, c]
    end
    return _runner_canonical_tensor_view(values, view.shape_dimensions, FP32)
end

function _compute_snapshot_tensor_view(view::TensorView{UInt32,1})
    n = Int(view.shape_dimensions[1])
    values = UInt32[view[i] for i = 1:n]
    return _runner_canonical_tensor_view(values, view.shape_dimensions, UINT32)
end

function _compute_prepare_staged_batch_arrays(
    configuration::ConfigurationRecord,
    input_source::TensorView,
    target_source::TensorView,
    input_sha256::Union{Nothing,AbstractString},
    target_sha256::Union{Nothing,AbstractString};
    verify_derived::Bool = true,
)
    model = configuration.model_configuration
    workload = _compute_require_training_workload(configuration)
    _require_graph_input(model, workload, input_source)
    _require_graph_target(model, workload, target_source)
    (input_sha256 === nothing) == (target_sha256 === nothing) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "batch source digests must be supplied together or omitted together",
        ),
    )
    input_owned =
        verify_derived ?
        _compute_snapshot_tensor_view(input_source::TensorView{Float32,2}) :
        input_source::TensorView{Float32,2}
    target_owned =
        verify_derived ? _compute_snapshot_tensor_view(target_source) : target_source
    if verify_derived
        _require_graph_target(model, workload, target_owned)
        in_sha = _engine_tensor_identity("input", input_owned)
        tgt_sha = _engine_tensor_identity("target", target_owned)
        if input_sha256 !== nothing
            _compute_require_sha256(input_sha256, "batch input_sha256") == in_sha &&
            _compute_require_sha256(target_sha256, "batch target_sha256") == tgt_sha ||
                throw(
                    OptimizerError(
                        :invalid_phase_authority,
                        "supplied batch source digest disagrees with TensorView content",
                    ),
                )
        end
    else
        in_sha = _compute_require_sha256(input_sha256, "batch input_sha256")
        tgt_sha = _compute_require_sha256(target_sha256, "batch target_sha256")
    end
    dtype = configuration.execution_configuration.compute_dtype
    if dtype === :bf16
        return (;
            input_host = _compute_matrix_from_tensor_view(input_owned, Core.BFloat16),
            target_host = _compute_target_matrix_from_tensor_view(
                model,
                workload,
                target_owned,
                Core.BFloat16,
            ),
            input_sha256 = in_sha,
            target_sha256 = tgt_sha,
            compute_dtype = dtype,
            loss_identity = workload.loss_identity,
        )
    elseif dtype === :fp32
        return (;
            input_host = _compute_matrix_from_tensor_view(input_owned, Float32),
            target_host = _compute_target_matrix_from_tensor_view(
                model,
                workload,
                target_owned,
                Float32,
            ),
            input_sha256 = in_sha,
            target_sha256 = tgt_sha,
            compute_dtype = dtype,
            loss_identity = workload.loss_identity,
        )
    end
    throw(CapabilityRefused("compute_training_compute_dtype_unsupported"))
end

function _compute_prepare_artifact_batch_arrays(
    configuration::ConfigurationRecord,
    input_artifact::RunnerArtifactPayload,
    target_artifact::RunnerArtifactPayload,
)
    decoded =
        _runner_native_phase_sources(configuration, input_artifact, target_artifact).source_tensor()
    return _compute_prepare_staged_batch_arrays(
        configuration,
        decoded.input,
        decoded.target,
        decoded.input_sha256,
        decoded.target_sha256;
        verify_derived = false,
    )
end
