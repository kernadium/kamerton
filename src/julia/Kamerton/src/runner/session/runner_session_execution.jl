"""Engine-owned preparation returns work_limit, run(count), and finish() callbacks."""
function _runner_prepare_forward_session end
function _runner_prepare_training_session end

_runner_prepare_forward_session(::AbstractRunnerExecutor, request, configuration, sources) =
    _runner_forward_not_implemented("this executor has no prepared forward session")

_runner_prepare_training_session(
    ::AbstractRunnerExecutor,
    request,
    configuration,
    sources,
) = _runner_forward_not_implemented("this executor has no prepared training session")

function _runner_prepare_session(executor, request, configuration, sources)
    return request.verb == "forward" ?
           _runner_prepare_forward_session(executor, request, configuration, sources) :
           _runner_prepare_training_session(executor, request, configuration, sources)
end

function _runner_session_response(opening, kind, sequence; fields...)
    return Dict{String,Any}(
        "kind" => kind,
        "sequence" => sequence,
        "session_id" => opening.nonce,
        (String(name) => value for (name, value) in fields)...,
    )
end

"""Finalize a completed ordinary prefix only after its controller closes the command stream."""
function _runner_session_finish(input, opening, operation, sequence, completed)
    1 <= completed <= opening.limit &&
    (operation.allows_positive_prefix || completed == opening.limit) ||
        throw(_runner_session_usage("FINISH requires a completed ordinary prefix"))
    eof(input) || throw(_runner_session_io("unexpected bytes follow FINISH"))
    return (; sequence, completed, result = Base.invokelatest(operation.finish))
end

"""Sequence controls only; each RUN callback must complete its actual cumulative work."""
function _runner_session_commands(input, output, opening, operation)
    completed = 0
    sequence = 0
    while sequence < _MAXIMUM_SAFE_JSON_INTEGER
        sequence += 1
        command = _runner_session_command(
            _runner_session_read_frame(input),
            sequence,
            opening.limit - completed,
        )
        if command.kind == "finish"
            return _runner_session_finish(input, opening, operation, sequence, completed)
        elseif command.kind == "empty"
            response = _runner_session_response(opening, "empty", sequence)
        else
            # Native package extensions can load during OPEN. Their returned
            # callbacks belong to that newer world, like the existing native port.
            actual = Base.invokelatest(operation.run, command.count)
            expected = completed + command.count
            actual isa Integer && !(actual isa Bool) && actual == expected ||
                throw(_runner_session_io("session owner returned an incomplete prefix"))
            completed = expected
            response = _runner_session_response(
                opening,
                "completed",
                sequence;
                completed_work = command.count,
                completed_total_work = completed,
            )
        end
        _runner_session_write_frame(output, response)
    end
    throw(_runner_session_usage("session sequence exhausted its exact integer domain"))
end

function _runner_session_sources(request, configuration, authenticated, limit::Int)
    if request.verb == "forward"
        return _runner_forward_sequence_sources(
            configuration,
            request,
            authenticated,
            limit,
        )
    end
    artifacts = Dict(artifact.reference.name => artifact for artifact in authenticated)
    ordinals = _runner_train_roles(request.inputs; session = true)
    cyclic_step_limit = _runner_has_train_sequence_control(request) ? limit : nothing
    admitted = _runner_train_step_state(configuration, artifacts)
    return (; artifacts, admitted, ordinals, cyclic_step_limit)
end

function _runner_session_prepare(executor, opening, base, prepare)
    request = opening.request
    request.verb in ("forward", "train") ||
        throw(_runner_session_usage("session requires ordinary forward or train"))
    request.verb == "forward" &&
        !_runner_is_forward_sequence(request) &&
        throw(_runner_session_usage("forward session requires an ordinary sequence"))
    configuration =
        _runner_admit_ordinary(executor, request; session = true)::ConfigurationRecord
    source = _runner_session_source(base)
    inputs = _runner_forward_read_inputs(
        request,
        configuration,
        base;
        session_limit = opening.limit,
    )
    authenticated = _authenticate_dispatch_inputs(request, inputs)
    sources = _runner_session_sources(request, configuration, authenticated, opening.limit)
    operation = prepare(executor, request, configuration, sources)
    operation.work_limit == opening.limit ||
        throw(_runner_session_usage("prepared owner allowance differs from OPEN"))
    return operation, source
end

function _runner_session_arguments(arguments)
    length(arguments) == 4 &&
    arguments[1] in ("forward", "train") &&
    Tuple(arguments[2:3]) == ("--session", "--report") ||
        throw(_runner_session_usage("expected VERB --session --report REPORT.json"))
    return nothing
end

function _runner_session_main(
    arguments;
    executor::AbstractRunnerExecutor,
    input::IO = stdin,
    output::IO = stdout,
    opening_bytes = nothing,
    prepare = _runner_prepare_session,
)
    _runner_session_arguments(arguments)
    opening = _runner_session_open(
        opening_bytes === nothing ? _runner_session_read_frame(input) : opening_bytes,
    )
    request, base = opening.request, pwd()
    request.verb == arguments[1] ||
        throw(_runner_session_usage("argv and session request verb disagree"))
    plan = RunnerPublicationPlan(
        request;
        request_directory = base,
        report_destination = String(arguments[4]),
    )
    writer = FileSystemRunnerArtifactWriter()
    _runner_prepare_publication_root!(plan)
    artifact_exists(writer, plan.report_destination) &&
        throw(_runner_session_io("session report destination must be unused"))
    terminal = nothing
    outcome = _runner_with_capability_outcome() do
        try
            operation, source = _runner_session_prepare(executor, opening, base, prepare)
            _runner_session_write_frame(
                output,
                _runner_session_response(
                    opening,
                    "ready",
                    0;
                    initial_request_sha256 = request.sha256,
                    source_binding = source,
                    session_work_limit = opening.limit,
                ),
            )
            terminal = _runner_session_commands(input, output, opening, operation)
            terminal.result
        catch error
            error isa _RunnerObservedCapabilityRefusal && rethrow()
            _runner_ordinary_failure(request, error)
        end
    end
    _runner_publish_process_outcome(plan, outcome, writer)
    if outcome.result.exit_code == 0
        _runner_session_write_frame(
            output,
            _runner_session_response(
                opening,
                "finished",
                terminal.sequence;
                completed_total_work = terminal.completed,
                report = _runner_session_report_reference(plan, base),
            ),
        )
    end
    return outcome.result.exit_code
end

"""Build the shared training-session handles over one retained owner or trajectory."""
function _runner_loaded_training_session(
    request,
    configuration,
    sources;
    step_loss_handle::Function,
    current_generation::Function,
    resolve_loss::Function,
    final_candidate::Function,
)
    sources.cyclic_step_limit !== nothing && return _runner_loaded_cyclic_training_session(
        request,
        configuration,
        sources;
        step_loss_handle,
        current_generation,
        resolve_loss,
        final_candidate,
    )
    completed = Ref(0)
    steps = Any[]
    ordinals = sources.ordinals
    function run(count)
        last_ordinal = completed[] + count
        _runner_train_chunk!(
            configuration,
            sources.artifacts,
            ordinals[(completed[]+1):last_ordinal],
            steps;
            step_loss_handle,
            current_generation,
            resolve_loss,
        )
        completed[] = last_ordinal
        return completed[]
    end
    function finish()
        return _runner_train_result(
            request,
            configuration,
            sources.artifacts,
            sources.admitted,
            final_candidate(),
            steps,
        )
    end
    return (; work_limit = length(ordinals), allows_positive_prefix = false, run, finish)
end

"""Build cyclic training-session handles: pre-decode once before READY, O(1) memory, FINISH-only loss readback."""
function _runner_loaded_cyclic_training_session(
    request,
    configuration,
    sources;
    step_loss_handle::Function,
    current_generation::Function,
    resolve_loss::Function,
    final_candidate::Function,
)
    work_limit = sources.cyclic_step_limit::Int
    ordinals = sources.ordinals
    prepared_sources =
        _runner_prepared_train_phase_sources(configuration, sources.artifacts, ordinals)
    completed = Ref(0)
    last_record = Ref{Any}(nothing)
    function run(count)
        last_record[] = _runner_train_cyclic_chunk!(
            ordinals,
            prepared_sources;
            start_step = completed[],
            count,
            step_loss_handle,
            current_generation,
        )
        completed[] += count
        return completed[]
    end
    function finish()
        record = last_record[]
        final_step = _runner_train_step_record(
            sources.artifacts,
            record.ordinal;
            incoming = record.incoming,
            loss = resolve_loss(record.loss_handle),
            outgoing = record.outgoing,
        )
        return _runner_cyclic_train_result(
            request,
            configuration,
            sources.artifacts,
            sources.admitted,
            final_candidate(),
            final_step,
            completed[],
        )
    end
    return (; work_limit, allows_positive_prefix = true, run, finish)
end

"""Pre-decode the finite cyclic batch set once before READY so RUN never reparses packs."""
function _runner_prepared_train_phase_sources(configuration, artifacts, ordinals)
    return map(ordinals) do ordinal
        input = artifacts["step_$(ordinal)_input"]
        target = artifacts["step_$(ordinal)_target"]
        decoded = _runner_native_phase_sources(configuration, input, target).source_tensor()
        (;
            input_name = input.reference.name,
            target_name = target.reference.name,
            source_tensor = () -> decoded,
        )
    end
end

"""Retain the existing native trajectory and defer its only checkpoint to FINISH."""
function _runner_prepare_resident_training_session(
    request,
    sources,
    trajectory;
    owned_runtime,
)
    return _runner_loaded_training_session(
        request,
        trajectory.configuration,
        sources;
        _runner_resident_train_callbacks(
            trajectory,
            sources.admitted.freeze;
            owned_runtime,
        )...,
    )
end

"""Reserve the original protocol pipe before native libraries can write to stdout."""
function _runner_session_process(operation::Function)
    input_descriptor = ccall(:dup, Cint, (Cint,), 0)
    input_descriptor >= 0 || throw(_runner_session_io("cannot duplicate session input"))
    input = Base.open(Base.RawFD(input_descriptor))
    try
        output_descriptor = ccall(:dup, Cint, (Cint,), 1)
        output_descriptor >= 0 ||
            throw(_runner_session_io("cannot duplicate session output"))
        output = Base.open(Base.RawFD(output_descriptor))
        try
            # POSIX FD_CLOEXEC = 1 and F_SETFD = 2: no descendant owns protocol pipes.
            for descriptor in (input_descriptor, output_descriptor)
                ccall(:fcntl, Cint, (Cint, Cint, Cint), descriptor, 2, 1) == 0 ||
                    throw(_runner_session_io("cannot isolate session descriptors"))
            end
            return redirect_stdout(stderr) do
                try
                    operation(input, output)
                finally
                    # Native stdio buffers must drain while descriptor one is still stderr.
                    Base.Libc.flush_cstdio()
                end
            end
        finally
            close(output)
        end
    finally
        close(input)
    end
end

"""Relay already-read OPEN bytes and remaining ingress to a route-scoped session child."""
function _runner_relay_session_child(
    command::Cmd,
    opening_bytes,
    input::IO,
    output::IO;
    label::String = "session",
)
    child = open(ignorestatus(command), "w", output)
    feeder = @async try
        _runner_session_write_bytes(child, opening_bytes)
        while !eof(input)
            write(child, readavailable(input))
            flush(child)
        end
    finally
        close(child.in)
    end
    try
        wait(child)
    finally
        istaskdone(feeder) || close(input)
        close(child)
        process_running(child) && kill(child)
        wait(child)
    end
    code = iszero(child.termsignal) ? child.exitcode : 128 + child.termsignal
    try
        wait(feeder)
    catch
        code == 0 && throw(_runner_session_io("$label ingress relay failed"))
    end
    return code
end
