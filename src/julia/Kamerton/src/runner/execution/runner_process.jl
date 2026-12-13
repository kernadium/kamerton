function _runner_forward_source_bound(configuration::ConfigurationRecord, role::String)
    role in (_RUNNER_FORWARD_CONTROL_ROLE, _RUNNER_TRAIN_CONTROL_ROLE) &&
        return _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT
    # Train's external role spelling does not change the input/target TensorPack bound.
    step = match(r"^step_[0-9]{8}_(input|target)\z", role)
    step === nothing || (role = String(step[1]::AbstractString))
    bound = _runner_optimizer_source_bound(configuration, role)
    bound === nothing || return bound
    model = configuration.model_configuration
    if role == "parameters"
        return _engine_state_resource_budget(plan_parameter_shapes(model)).maximum_file_byte_count
    end
    # Graph sources exist only under a workload; a batchless request (reset-neurons) never reaches here.
    workload = configuration.workload_configuration::WorkloadConfiguration
    # Derived from one rank-at-most-two TensorPack entry, maximum canonical name,
    # header and alignment; shared with _native_phase_tensor's 640-byte bound.
    count = big(workload.batch_size)
    if role == "input"
        count *= model.input_width
    elseif role == "target" && workload.loss_identity === :mean_squared_error
        count *= model.output_width
    end
    return 640 + 4 * count
end

"""Refuse a declared input extent that its role can never lawfully have, before reading bytes."""
function _runner_require_input_extent(
    configuration::ConfigurationRecord,
    reference::RunnerArtifactReference,
)
    if reference.name in (
        "activation_cache",
        "activation_cache_report",
        "gradient_snapshot_report",
        "diagnostic_capture",
        "diagnostic_capture_report",
    )
        # A dump has no workload: the authenticated cache carries its original shape.
        # Bound this read by its declared extent; the TensorPack decoder then enforces
        # that same finite budget and the native inventory. No new resource ceiling.
        reference.byte_count < typemax(Int) || throw(
            RunnerError(:input_digest_mismatch, "cache extent exceeds local file indexing"),
        )
    elseif reference.name == "initialization_input"
        reference.byte_count == _RUNNER_INITIALIZATION_INPUT_BYTE_COUNT || throw(
            RunnerError(
                :input_digest_mismatch,
                "initialization input extent differs from its exact encoded size",
            ),
        )
    else
        reference.byte_count <=
        _runner_forward_source_bound(configuration, reference.name) &&
        reference.byte_count < typemax(Int) || throw(
            RunnerError(
                :input_digest_mismatch,
                "input extent exceeds its configured TensorPack bound",
            ),
        )
    end
    return nothing
end

function _runner_require_session_limit(count::Int, session_limit::Union{Nothing,Int})
    session_limit === nothing ||
        count == session_limit ||
        throw(_runner_session_usage("OPEN allowance differs from the ordinary request"))
    return nothing
end

function _runner_read_sequence_control(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    base::String,
    session_limit::Union{Nothing,Int},
)
    session = session_limit !== nothing
    if request.verb == "forward" && _runner_is_forward_sequence(request)
        reference = only(
            input for input in request.inputs if input.name == _RUNNER_FORWARD_CONTROL_ROLE
        )
        payload = _runner_read_ordinary_input(configuration, reference, base)
        _runner_require_session_limit(
            _runner_forward_sequence_count(request, payload; session),
            session_limit,
        )
        return _RUNNER_FORWARD_CONTROL_ROLE, payload
    elseif session && request.verb == "train"
        if _runner_has_train_sequence_control(request)
            reference = only(
                input for
                input in request.inputs if input.name == _RUNNER_TRAIN_CONTROL_ROLE
            )
            payload = _runner_read_ordinary_input(configuration, reference, base)
            _runner_require_session_limit(
                _runner_train_sequence_count(request, payload),
                session_limit,
            )
            return _RUNNER_TRAIN_CONTROL_ROLE, payload
        end
        _runner_require_session_limit(
            length(_runner_train_roles(request.inputs; session = true)),
            session_limit,
        )
    end
    return nothing, nothing
end

function _runner_forward_read_inputs(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    base::String;
    session_limit::Union{Nothing,Int} = nothing,
)
    control_role, control =
        _runner_read_sequence_control(request, configuration, base, session_limit)
    return map(request.inputs) do reference
        control !== nothing && reference.name == control_role ? control :
        _runner_read_ordinary_input(configuration, reference, base)
    end
end

function _runner_read_ordinary_input(configuration, reference, base)
    _runner_require_input_extent(configuration, reference)
    path = _runner_resolve_path(base, reference.path)
    bytes = open(path, "r") do stream
        # One extra byte detects trailing data without reading an unbounded file.
        read(stream, Int(reference.byte_count) + 1)
    end
    try
        return RunnerArtifactPayload(reference, bytes)
    catch error
        error isa RunnerError && error.code === :output_set_mismatch || rethrow()
        throw(RunnerError(:input_digest_mismatch, error.message))
    end
end

"""Refuse recipe FP16 before dispatch without treating it as a hardware capability answer."""
function _runner_require_training_dtype(request::RunnerRequest)
    execution = request.requested_execution
    requested_fp16 = :fp16 in (
        execution.master_dtype,
        execution.compute_dtype,
        execution.accumulation_dtype,
        execution.storage_dtype,
    )
    configuration = Dict(_parse_json(_runner_bytes(request.configuration_json)).members)
    configured_execution = get(configuration, "execution_configuration", nothing)
    configured_fp16 =
        configured_execution isa _JsonObject && any(
            member ->
                member.first in
                ("master_dtype", "compute_dtype", "accumulation_dtype", "storage_dtype") &&
                member.second == "fp16",
            configured_execution.members,
        )
    (requested_fp16 || configured_fp16) &&
        throw(RunnerError(:fp16_not_in_training_recipe, "fp16_not_in_training_recipe"))
    return nothing
end

"""Admit one ordinary request by verb; every ordinary verb shares the authenticated ingress."""
function _runner_admit_ordinary(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest;
    session::Bool = false,
)
    _runner_require_training_dtype(request)
    if request.verb == "inspect"
        _runner_admit_inspect(executor, request, _runner_graph_configuration(request))
        _runner_forward_not_implemented(
            "inspect diagnostic snapshot codec and namespace binding are not activated",
        )
    end
    if request.verb == "selftest"
        _runner_admit_selftest_execution(executor, request.requested_execution)
        return nothing
    end
    if request.verb in ("backward-from-cache", "dump-activations")
        configuration = _runner_graph_configuration(request)
        _runner_admit_cache_consumer(executor, request, configuration)
        return configuration
    end
    request.verb == "backward" && return _runner_admit_backward(
        executor,
        request,
        _runner_backward_configuration(request),
    )
    request.verb == "init" && return _runner_admit_initialization(
        executor,
        request,
        _runner_initialization_configuration(request),
    )
    request.verb == "train-step" && return _runner_admit_train_step(
        executor,
        request,
        _runner_train_step_configuration(request),
    )
    request.verb == "train" && return _runner_admit_train(
        executor,
        request,
        _runner_graph_configuration(request);
        session,
    )
    request.verb == "apply-optimizer" && return _runner_admit_apply_optimizer(
        executor,
        request,
        _runner_apply_configuration(request),
    )
    request.verb == "reset-neurons" && return _runner_admit_reset_neurons(
        executor,
        request,
        _runner_reset_configuration(request),
    )
    return _runner_admit_forward(executor, request, _runner_forward_configuration(request))
end

function _runner_ordinary_failure(request::RunnerRequest, error)
    request.verb == "init" && return _runner_initialization_failure(request, error)
    request.verb == "train-step" && return _runner_train_step_failure(request, error)
    request.verb == "train" && return _runner_train_failure(request, error)
    request.verb == "apply-optimizer" && return _runner_apply_failure(request, error)
    request.verb == "reset-neurons" && return _runner_reset_failure(request, error)
    return _runner_operation_failure(
        request,
        error,
        request.verb == "backward" ? "backward" : "forward",
    )
end

function _runner_ordinary_process(
    request::RunnerRequest,
    base::String,
    report::String;
    executor::AbstractRunnerExecutor,
)
    writer = FileSystemRunnerArtifactWriter()
    plan = RunnerPublicationPlan(
        request;
        request_directory = base,
        report_destination = report,
    )
    _runner_prepare_publication_root!(plan)
    _runner_require_unused_report_destination(writer, plan)
    outcome = _runner_with_capability_outcome() do
        try
            configuration = _runner_admit_ordinary(executor, request)
            inputs =
                request.verb == "selftest" ? () :
                _runner_forward_read_inputs(
                    request,
                    configuration::ConfigurationRecord,
                    base,
                )
            _execute_runner_request(executor, request, inputs)
        catch error
            error isa _RunnerObservedCapabilityRefusal && rethrow()
            _runner_ordinary_failure(request, error)
        end
    end
    _runner_publish_process_outcome(plan, outcome, writer)
    return outcome.result.exit_code
end

# Existing ordinary argv contract; this development entrypoint registers no engine. The
# capabilities verb advertises only what its executed assessment retains as evidence.
function _runner_ordinary_invocation(arguments)
    length(arguments) == 5 && arguments[2] == "--request" && arguments[4] == "--report" ||
        throw(
            RunnerError(
                :invalid_request,
                "expected VERB --request REQUEST.json --report REPORT.json",
            ),
        )
    path = abspath(arguments[3])
    bytes = open(path, "r") do stream
        read(stream, _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT + 1)
    end
    request = parse_request(bytes)
    request.verb == arguments[1] ||
        throw(RunnerError(:invalid_request, "argv and request verb disagree"))
    return request, path, String(arguments[5])
end

"""Isolate stdout/stderr during ordinary report-first work; replay to stderr on crash."""
function _runner_capture_ordinary_streams(operation::Function)
    flush(stdout)
    flush(stderr)
    Base.Libc.flush_cstdio()
    path, capture = mktemp()
    rm(path; force = true)
    try
        return redirect_stdout(capture) do
            redirect_stderr(capture) do
                try
                    return operation()
                finally
                    flush(stdout)
                    flush(stderr)
                    Base.Libc.flush_cstdio()
                end
            end
        end
    catch
        flush(capture)
        seekstart(capture)
        bytes = read(capture)
        isempty(bytes) || write(stderr, bytes)
        flush(stderr)
        rethrow()
    finally
        close(capture)
    end
end

function _runner_ordinary_main(arguments; executor::AbstractRunnerExecutor)
    request, path, report = _runner_ordinary_invocation(arguments)
    return _runner_dispatch_invocation(request, path, report; executor)
end

function _runner_dispatch_invocation(request::RunnerRequest, path, report; executor)
    return _runner_capture_ordinary_streams() do
        request.verb == "capabilities" && return _runner_capabilities_process(
            executor,
            request,
            dirname(path),
            report,
            basename(path),
        )
        return _runner_ordinary_process(request, dirname(path), report; executor)
    end
end
