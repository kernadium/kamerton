# PROTOCOL-001: bounded ordinary forward, not a timing verb.
const _RUNNER_FORWARD_CONTROL_ROLE = "forward_sequence_control"
const _RUNNER_FORWARD_CONTROL_SCHEMA = "kamerton.forward-sequence-control/v1"
const _RUNNER_MAXIMUM_FORWARD_COUNT = 4096
const _RUNNER_MAXIMUM_SESSION_SEQUENCE_COUNT = 2147483647
# Same conservative retained-file allowance used by the existing training harness.
const _RUNNER_MAXIMUM_SEQUENCE_DISTINCT_INPUTS = (4096 - 6) ÷ 2

function _runner_admit_forward_sequence_execution end

_runner_admit_forward_sequence_execution(::AbstractRunnerExecutor, configuration) =
    _runner_forward_not_implemented(
        "resident forward sequence is not implemented by this executor",
    )

_runner_is_forward_sequence(request) = any(
    input ->
        input.name == _RUNNER_FORWARD_CONTROL_ROLE || startswith(input.name, "step_"),
    request.inputs,
)

function _runner_forward_sequence_roles(request)
    optional = Set(("parameter_state_report", "last_reset_event"))
    references = Dict(input.name => input for input in request.inputs)
    names = Set(keys(references))
    all(name -> name in names, ("parameters", _RUNNER_FORWARD_CONTROL_ROLE)) ||
        throw(ConfigurationError("forward sequence requires parameters and its control"))
    "last_reset_event" in names &&
        !("parameter_state_report" in names) &&
        throw(ConfigurationError("last_reset_event requires parameter_state_report"))
    steps =
        setdiff(names, union(optional, Set(("parameters", _RUNNER_FORWARD_CONTROL_ROLE))))
    1 <= length(steps) <= _RUNNER_MAXIMUM_SEQUENCE_DISTINCT_INPUTS || throw(
        ConfigurationError("forward distinct-input count is outside its resource bound"),
    )
    ordered = ["step_$(lpad(string(index - 1), 8, '0'))_input" for index = 1:length(steps)]
    steps == Set(ordered) || throw(
        ConfigurationError("forward input roles must be contiguous eight-digit ordinals"),
    )
    identities =
        Set((references[name].byte_count, references[name].sha256) for name in ordered)
    length(identities) == length(ordered) || throw(
        ConfigurationError("forward sequence requires distinct input artifact identities"),
    )
    return ordered
end

function _runner_admit_forward_sequence(request, configuration)
    _runner_forward_sequence_roles(request)
    configuration.optimizer_configuration === nothing &&
    configuration.workload_configuration.loss_identity === nothing &&
    Tuple(output.name for output in request.expected_outputs) == ("output",) || throw(
        ConfigurationError("forward sequence requires weights only and one final output"),
    )
    return nothing
end

function _runner_sequence_control_count(
    payload,
    expected_schema::String,
    count_field::String,
    distinct_count::Int,
    maximum::Int;
    operation::String,
    role_label::String,
)
    _runner_require_protocol_json(payload.reference; operation)
    bytes = _runner_bytes(payload.bytes)
    _check_runner_json_depth(bytes)
    document = _parse_json(bytes)
    control = _runner_closed_object(document, ("schema", count_field), role_label)
    count = control[count_field]
    control["schema"] == expected_schema &&
    count isa Integer &&
    !(count isa Bool) &&
    distinct_count <= count <= maximum &&
    _canonical_json(document) == bytes || throw(
        ConfigurationError(
            "$role_label requires canonical schema and integer K <= N <= $maximum",
        ),
    )
    return Int(count)
end

function _runner_forward_sequence_count(request, payload; session::Bool = false)
    # Only the framed service treats this count as an allowance, never as cold work.
    maximum =
        session ? _RUNNER_MAXIMUM_SESSION_SEQUENCE_COUNT : _RUNNER_MAXIMUM_FORWARD_COUNT
    return _runner_sequence_control_count(
        payload,
        _RUNNER_FORWARD_CONTROL_SCHEMA,
        "forward_count",
        length(_runner_forward_sequence_roles(request)),
        maximum;
        operation = "forward",
        role_label = "forward control",
    )
end

function _runner_forward_sequence_sources(
    configuration,
    request,
    authenticated,
    forward_count::Int,
)
    artifacts = Dict(artifact.reference.name => artifact for artifact in authenticated)
    generation = _runner_state_producer_generation(artifacts; consumer = :graph)
    parameters =
        _runner_forward_parameters(configuration, artifacts["parameters"]; generation)
    inputs = map(_runner_forward_sequence_roles(request)) do name
        _runner_forward_sequence_input(configuration, artifacts[name])
    end
    return (; parameters, inputs, forward_count, output_names = ("output",))
end

function _runner_forward_sequence_sources(configuration, request, authenticated)
    control = only(
        artifact for artifact in authenticated if
        artifact.reference.name == _RUNNER_FORWARD_CONTROL_ROLE
    )
    count = _runner_forward_sequence_count(request, control)
    return _runner_forward_sequence_sources(configuration, request, authenticated, count)
end

"""Function barrier: one typed loaded owner executes each actual pass in cyclic order."""
function _runner_predict_sequence!(owner, inputs::AbstractVector, count; observe = nothing)
    first_count = owner.completed_count
    result = nothing
    for ordinal = 1:count
        index = Int(mod1(Base.checked_add(first_count, UInt64(ordinal)), length(inputs)))
        result = predict!(owner, inputs[index])
        owner.completed_count == Base.checked_add(first_count, UInt64(ordinal)) || throw(
            EngineError(
                :prediction_execution_failed,
                "loaded forward execution count differs",
            ),
        )
        observe === nothing || observe(result, index)
    end
    owner.completed_count == Base.checked_add(first_count, UInt64(count)) || throw(
        EngineError(:prediction_execution_failed, "loaded forward prefix is incomplete"),
    )
    return result
end

"""Build shared loaded-forward session handles with route-owned record conversion."""
function _runner_loaded_forward_session(
    ::Type{ResultType},
    request,
    sources,
    owner,
    output_record::Function;
    run_scope::Function = operation -> operation(),
) where {ResultType}
    result = Ref{Union{Nothing,ResultType}}(nothing)
    function run(count)
        result[] = run_scope() do
            _runner_predict_sequence!(owner, sources.inputs, count)
        end
        return owner.completed_count
    end
    function finish()
        record = output_record(result[])
        outputs = _runner_native_forward_payloads(request, (record,))
        return _runner_forward_result(request, 0, outputs, nothing)
    end
    return (;
        work_limit = sources.forward_count,
        allows_positive_prefix = true,
        run,
        finish,
    )
end

function _runner_forward_sequence_input(configuration, payload)
    reference = payload.reference
    normalized = RunnerArtifactReference(
        "input",
        reference.contract_id,
        reference.media_type,
        reference.path,
        reference.byte_count,
        reference.sha256,
    )
    workload, model =
        configuration.workload_configuration, configuration.model_configuration
    input = _native_phase_tensor(
        RunnerArtifactPayload(normalized, _runner_bytes(payload.bytes)),
        "input",
        (workload.batch_size, model.input_width),
        FP32;
        expected_name = "input",
    )
    foreach(_require_finite, input)
    return input
end
