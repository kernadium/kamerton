function _require_contiguous_runner_train_pairs(ordinals, pairs)
    for (index, ordinal) in enumerate(ordinals)
        ordinal == lpad(string(index - 1), 8, '0') &&
        pairs[ordinal] == Set(("input", "target")) || throw(
            ConfigurationError(
                "train input/target pairs must be complete and contiguous from 00000000",
            ),
        )
    end
    return nothing
end

"""
Ordinary host train (PROTOCOL-001): one authenticated initial or producer-bound state, a
nonempty contiguous sequence of batches, one freeze selection, and private native step candidates.
Only the final four state artifacts and the complete inline step provenance publish, report last.
"""
const _RUNNER_TRAIN_INPUTS =
    Tuple(row for row in _RUNNER_TRAIN_STEP_INPUTS if row.first ∉ ("input", "target"))
const _RUNNER_TRAIN_OUTPUTS =
    Tuple(row for row in _RUNNER_TRAIN_STEP_OUTPUTS if startswith(row.first, "next_"))
const _RUNNER_TRAIN_OPTIONAL_INPUTS = ("parameter_state_report", "last_reset_event")
const _RUNNER_TRAIN_CONTROL_ROLE = "train_sequence_control"
const _RUNNER_TRAIN_CONTROL_SCHEMA = "kamerton.train-sequence-control/v1"

_runner_has_train_sequence_control(request::RunnerRequest) =
    any(input -> input.name == _RUNNER_TRAIN_CONTROL_ROLE, request.inputs)

function _runner_train_sequence_count(request::RunnerRequest, payload)
    ordinals = _runner_train_roles(request.inputs; session = true)
    return _runner_sequence_control_count(
        payload,
        _RUNNER_TRAIN_CONTROL_SCHEMA,
        "step_count",
        length(ordinals),
        _RUNNER_MAXIMUM_SESSION_SEQUENCE_COUNT;
        operation = "train",
        role_label = "train control",
    )
end

function _require_distinct_runner_train_pairs(ordinals, references)
    1 <= length(ordinals) <= _RUNNER_MAXIMUM_SEQUENCE_DISTINCT_INPUTS || throw(
        ConfigurationError(
            "cyclic train distinct-pair count is outside its 1..$(_RUNNER_MAXIMUM_SEQUENCE_DISTINCT_INPUTS) resource bound",
        ),
    )
    by_name = Dict(reference.name => reference for reference in references)
    identities = Set(
        (
            by_name["step_$(ordinal)_input"].byte_count,
            by_name["step_$(ordinal)_input"].sha256,
            by_name["step_$(ordinal)_target"].byte_count,
            by_name["step_$(ordinal)_target"].sha256,
        ) for ordinal in ordinals
    )
    length(identities) == length(ordinals) || throw(
        ConfigurationError(
            "cyclic train sequence requires distinct (input, target) pair identities",
        ),
    )
    return nothing
end

# Private family dispatch over existing resident owners. Only adapters execute
# numerical steps or read device values; request sequencing and transcript own here.
function _runner_resident_step! end
function _runner_resident_candidate end
# The step and candidate fallbacks take the real methods' arguments and keywords and fail
# exactly as a missing method does (MethodError). They let JET's package analysis, which
# loads no backend extension, resolve the calls below while still reporting a wrong one.
_runner_resident_step!(
    trajectory,
    phase_sources::NamedTuple,
    freeze;
    capture_groups::Tuple = (),
    batch_identity,
    owned_runtime,
) = throw(MethodError(_runner_resident_step!, (trajectory, phase_sources, freeze)))
function _runner_resident_loss_handle end
function _runner_resident_loss_value end
_runner_resident_candidate(trajectory, checkpoint_candidate) =
    throw(MethodError(_runner_resident_candidate, (trajectory, checkpoint_candidate)))
function _runner_resident_step_products end

"""Route callbacks shared by one-shot, non-cyclic session, and cyclic session resident training."""
function _runner_resident_train_callbacks(trajectory, freeze; owned_runtime)
    checkpoint_candidate = owned_runtime === nothing ? nothing : owned_runtime.checkpoint
    return (;
        step_loss_handle = phase_source -> _runner_resident_loss_handle(
            trajectory,
            _runner_resident_step!(
                trajectory,
                phase_source,
                freeze;
                batch_identity = _RUNNER_TRAIN_STEP_BATCH_IDENTITY,
                owned_runtime,
            ),
        ),
        current_generation = () ->
            trajectory.optimizer_trajectory.current_state.parameter_generation_id.value,
        resolve_loss = loss_handle -> _runner_resident_loss_value(trajectory, loss_handle),
        final_candidate = () ->
            _runner_resident_candidate(trajectory, checkpoint_candidate),
    )
end

function _runner_checkpoint_candidate(configuration, checkpoint)
    parameters = _load_parameter_registry(
        configuration.model_configuration,
        checkpoint.parameter_state.bytes,
        checkpoint.parameter_state.artifact,
    )
    state = load_state(
        OptimizerStateBindings(configuration, parameters),
        checkpoint.optimizer_state,
    )
    return (; parameter_registry = parameters, state_and_ledger = state)
end

function _runner_resident_training_products(
    request::RunnerRequest,
    sources,
    trajectory;
    owned_runtime = nothing,
)
    request.verb in ("train-step", "train") || throw(
        RunnerError(
            :operation_not_implemented,
            "resident training products require train-step or train",
        ),
    )
    groups = _runner_capture_groups(sources)
    request.verb == "train" &&
        !isempty(groups) &&
        throw(
            RunnerError(
                :operation_not_implemented,
                "capture preparation supports one train-step only",
            ),
        )
    admitted, artifacts = sources.admitted, sources.artifacts
    policy = (; batch_identity = _RUNNER_TRAIN_STEP_BATCH_IDENTITY, owned_runtime)
    if request.verb == "train"
        callbacks =
            _runner_resident_train_callbacks(trajectory, admitted.freeze; owned_runtime)
        steps = Any[]
        _runner_train_chunk!(
            trajectory.configuration,
            artifacts,
            sources.ordinals,
            steps;
            callbacks.step_loss_handle,
            callbacks.current_generation,
            callbacks.resolve_loss,
        )
        return (; candidate = callbacks.final_candidate(), steps)
    end
    arguments = (
        trajectory,
        _runner_native_phase_sources(
            trajectory.configuration,
            artifacts["input"],
            artifacts["target"],
        ),
        admitted.freeze,
    )
    result =
        isempty(groups) ? _runner_resident_step!(arguments...; policy...) :
        _runner_resident_step!(arguments...; capture_groups = groups, policy...)
    return _runner_resident_step_products(trajectory, result, owned_runtime)
end

function _runner_train_step_record(artifacts, ordinal::String; incoming, loss, outgoing)
    return Dict{String,Any}(
        "step_ordinal" => ordinal,
        "input_artifact_identity" =>
            _runner_content_identity(artifacts["step_$(ordinal)_input"].reference),
        "target_artifact_identity" =>
            _runner_content_identity(artifacts["step_$(ordinal)_target"].reference),
        # The scalar is the stored fp32 loss, widened exactly only by JSON serialization.
        "loss" => loss,
        "incoming_parameter_generation_id" => incoming,
        "outgoing_parameter_generation_id" => outgoing,
    )
end

"""Execute a contiguous batch slice over one owner/trajectory and append the shared step transcript."""
function _runner_train_chunk!(
    configuration,
    artifacts,
    ordinals,
    steps;
    step_loss_handle::Function,
    current_generation::Function,
    resolve_loss::Function,
)
    for ordinal in ordinals
        input = artifacts["step_$(ordinal)_input"]
        target = artifacts["step_$(ordinal)_target"]
        incoming = current_generation()
        loss_handle =
            step_loss_handle(_runner_native_phase_sources(configuration, input, target))
        loss = resolve_loss(loss_handle)
        outgoing = current_generation()
        push!(
            steps,
            _runner_train_step_record(artifacts, ordinal; incoming, loss, outgoing),
        )
    end
    return nothing
end

"""Advance `count` wrapped cyclic steps starting after `start_step`, retaining only the final loss handle."""
function _runner_train_cyclic_chunk!(
    ordinals,
    prepared_sources;
    start_step::Int,
    count::Int,
    step_loss_handle::Function,
    current_generation::Function,
)
    period = length(ordinals)
    last_record = nothing
    for offset = 1:count
        slot = mod1(start_step + offset, period)
        incoming = current_generation()
        loss_handle = step_loss_handle(prepared_sources[slot])
        outgoing = current_generation()
        last_record = (; ordinal = ordinals[slot], incoming, loss_handle, outgoing)
    end
    return last_record
end

function _admit_runner_train_input_role!(mandatory, pairs, reference, session::Bool)
    name = reference.name
    if haskey(mandatory, name)
        _runner_require_identity(reference, mandatory[name], "input $name")
    elseif name in _RUNNER_TRAIN_OPTIONAL_INPUTS
        _runner_require_protocol_json(reference; operation = "train")
    elseif name == _RUNNER_TRAIN_CONTROL_ROLE
        session || throw(
            ConfigurationError(
                "train_sequence_control is permitted only in ordinary --session train",
            ),
        )
        _runner_require_protocol_json(reference; operation = "train")
    else
        matched = match(r"^step_([0-9]{8})_(input|target)\z", name)
        matched === nothing &&
            throw(ConfigurationError("train input role is unknown or malformed"))
        _runner_require_tensorpack(reference; operation = "train")
        push!(
            get!(pairs, String(matched[1]::AbstractString), Set{String}()),
            String(matched[2]::AbstractString),
        )
    end
    return nothing
end

"""Validate the exact train input roles and return their contiguous eight-digit ordinals."""
function _runner_train_roles(references; session::Bool = false)
    mandatory = Dict(_RUNNER_TRAIN_INPUTS)
    names = Set{String}()
    pairs = Dict{String,Set{String}}()
    for reference in references
        name = reference.name
        name in names && throw(ConfigurationError("train input role occurs twice"))
        push!(names, name)
        _admit_runner_train_input_role!(mandatory, pairs, reference, session)
    end
    issubset(keys(mandatory), names) ||
        throw(ConfigurationError("train shared input roles are incomplete"))
    isempty(pairs) &&
        throw(ConfigurationError("train requires at least one input/target pair"))
    ordinals = sort!(collect(keys(pairs)))
    _require_contiguous_runner_train_pairs(ordinals, pairs)
    _RUNNER_TRAIN_CONTROL_ROLE in names &&
        _require_distinct_runner_train_pairs(ordinals, references)
    return Tuple(ordinals)
end

function _runner_admit_train(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord;
    session::Bool = false,
)
    request.verb == "train" ||
        _runner_forward_not_implemented("only ordinary train is routed here")
    configuration.optimizer_configuration isa OptimizerConfiguration ||
        throw(ConfigurationError("train requires a training configuration"))
    workload = configuration.workload_configuration
    workload isa WorkloadConfiguration && workload.loss_identity !== nothing ||
        throw(ConfigurationError("train requires a nonnull workload and loss"))
    _runner_train_roles(request.inputs; session)
    outputs = Dict(_RUNNER_TRAIN_OUTPUTS)
    Set(output.name for output in request.expected_outputs) == Set(keys(outputs)) || throw(
        ConfigurationError(
            "train output roles must be exactly the four final-state artifacts",
        ),
    )
    for output in request.expected_outputs
        _runner_require_identity(output, outputs[output.name], "output $(output.name)")
    end
    _runner_admit_train_step_execution(executor, configuration.execution_configuration)
    return configuration
end


_runner_train_failure(request::RunnerRequest, error) =
    _runner_optimizer_failure(request, error, "train")

function _runner_native_train_execution_steps(
    executor::AbstractRunnerExecutor,
    request,
    configuration,
    artifacts,
    admitted,
    ordinals,
)
    products = _runner_native_training_products(
        executor,
        request,
        configuration,
        (; artifacts, admitted, ordinals),
    )
    length(products.steps) == length(ordinals) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "native train must return exactly its requested contiguous steps",
        ),
    )
    return products.candidate, products.steps
end

function _runner_execute_train(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    inputs::Tuple,
)
    try
        configuration =
            _runner_admit_train(executor, request, _runner_graph_configuration(request))
        artifacts = Dict(
            artifact.reference.name => artifact for
            artifact in _authenticate_dispatch_inputs(request, inputs)
        )
        admitted = _runner_train_step_state(configuration, artifacts)
        ordinals = _runner_train_roles(request.inputs)
        candidate, steps = _runner_train_execution_steps(
            executor,
            request,
            configuration,
            artifacts,
            admitted,
            ordinals,
        )
        return _runner_train_result(
            request,
            configuration,
            artifacts,
            admitted,
            candidate,
            steps,
        )
    catch error
        return _runner_train_failure(request, error)
    end
end

"""Encode final-state outputs and provenance shared by contiguous and cyclic train."""
function _runner_publish_train_result(
    request,
    configuration,
    artifacts,
    admitted,
    candidate,
    steps,
    update_count_delta::UInt64,
)
    outputs, evidence = _runner_apply_products(
        request,
        configuration,
        artifacts,
        admitted.parameters,
        admitted,
        candidate;
        update_count_delta,
    )
    return _runner_apply_result(
        request,
        outputs,
        evidence,
        admitted.descriptor.configuration_sha;
        train_steps = steps,
    )
end

"""The ordinary final-state encoder for contiguous one-request and non-cyclic session train."""
function _runner_train_result(request, configuration, artifacts, admitted, candidate, steps)
    ordinals = _runner_train_roles(request.inputs)
    length(steps) == length(ordinals) ||
        throw(OptimizerError(:invalid_phase_authority, "train transcript is incomplete"))
    return _runner_publish_train_result(
        request,
        configuration,
        artifacts,
        admitted,
        candidate,
        steps,
        UInt64(length(ordinals)),
    )
end

"""The ordinary final-state encoder for cyclic session train with single final-step provenance."""
function _runner_cyclic_train_result(
    request,
    configuration,
    artifacts,
    admitted,
    candidate,
    final_step::Dict{String,Any},
    executed_steps::Int,
)
    return _runner_publish_train_result(
        request,
        configuration,
        artifacts,
        admitted,
        candidate,
        Any[final_step],
        UInt64(executed_steps),
    )
end
