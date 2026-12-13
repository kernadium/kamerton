# Shared live-pipe driver and backend synchronization wrapper for session completion
# delayed-completion controls (bounded ACK reads, detached-wait mutations, extra holds).

isdefined(@__MODULE__, :_native_cyclic_training_fixture) ||
    include("../../runner/session/runner_native_session_test_support.jl")

mutable struct _DelayedSyncComputeBackend{B<:Kamerton.AbstractComputeBackend} <:
               Kamerton.AbstractComputeBackend
    inner::B
    arrived::Channel{Any}
    release::Channel{Nothing}
    mode::Symbol
    observed_sync_values::Vector{Any}
    detached_tasks::Vector{Task}
end

function _DelayedSyncComputeBackend(inner::B; mode::Symbol = :hold) where {B}
    return _DelayedSyncComputeBackend{B}(
        inner,
        Channel{Any}(8),
        Channel{Nothing}(8),
        mode,
        Any[],
        Task[],
    )
end

Kamerton.backend_array(b::_DelayedSyncComputeBackend, values::AbstractArray) =
    Kamerton.backend_array(b.inner, values)
Kamerton.backend_to_host(b::_DelayedSyncComputeBackend, values::AbstractArray) =
    Kamerton.backend_to_host(b.inner, values)
Kamerton.backend_to_host(b::_DelayedSyncComputeBackend, value::Number) =
    Kamerton.backend_to_host(b.inner, value)
Kamerton.backend_capabilities(b::_DelayedSyncComputeBackend) =
    Kamerton.backend_capabilities(b.inner)
Kamerton.backend_gemm_f32_nt(
    b::_DelayedSyncComputeBackend,
    l::AbstractMatrix,
    r::AbstractMatrix,
) = Kamerton.backend_gemm_f32_nt(b.inner, l, r)
Kamerton.backend_gemm_f32_nn(
    b::_DelayedSyncComputeBackend,
    l::AbstractMatrix,
    r::AbstractMatrix,
) = Kamerton.backend_gemm_f32_nn(b.inner, l, r)
Kamerton.backend_gemm_f32_tn(
    b::_DelayedSyncComputeBackend,
    l::AbstractMatrix,
    r::AbstractMatrix,
) = Kamerton.backend_gemm_f32_tn(b.inner, l, r)
Kamerton.compute_linear_f32(
    b::_DelayedSyncComputeBackend,
    input::AbstractMatrix,
    weight_f32::AbstractMatrix,
) = Kamerton.compute_linear_f32(b.inner, input, weight_f32)
Kamerton.backend_execution_scope(op::Function, b::_DelayedSyncComputeBackend) =
    Kamerton.backend_execution_scope(op, b.inner)

function Kamerton.backend_compile_step(
    b::_DelayedSyncComputeBackend,
    step_fn;
    donate::Bool = false,
    sync::Bool = true,
)
    compiled = Kamerton.backend_compile_step(b.inner, step_fn; donate, sync)
    return (args...) -> compiled(map(a -> a === b ? b.inner : a, args)...)
end

function Kamerton.backend_synchronize(b::_DelayedSyncComputeBackend, value)
    Kamerton.backend_synchronize(b.inner, value)
    push!(b.observed_sync_values, value)
    if b.mode === :detached_mutation
        task = @async begin
            put!(b.arrived, :sync)
            try
                take!(b.release)
            catch
            end
        end
        push!(b.detached_tasks, task)
        return nothing
    end
    put!(b.arrived, :sync)
    take!(b.release)
    b.mode === :extra_hold && take!(b.release)
    return nothing
end

function _read_session_frame_bounded(stream::IO, timeout_seconds::Float64)
    reader = @async begin
        frame_bytes = Kamerton._runner_session_read_frame(stream)
        Dict(Kamerton._runner_session_object(frame_bytes).members)
    end
    status = timedwait(() -> istaskdone(reader), timeout_seconds; pollint = 0.005)
    status === :ok || return nothing
    return fetch(reader)
end

function _take_channel_bounded(ch::Channel, timeout_seconds::Float64)
    status = timedwait(() -> isready(ch), timeout_seconds; pollint = 0.005)
    status === :ok || return nothing
    return take!(ch)
end

function _write_session_frame_live(stream::IO, payload::Dict{String,Any})
    Kamerton._runner_session_write_frame(stream, payload)
    flush(stream)
    return nothing
end

struct _ComputeTrainSessionExecutor <: Kamerton.AbstractRunnerExecutor end

Kamerton._runner_admit_ordinary(
    ::_ComputeTrainSessionExecutor,
    request::Kamerton.RunnerRequest;
    session::Bool = false,
) = authenticated_configuration_fixture(
    Vector{UInt8}(codeunits(request.configuration_json)),
)

function _compute_train_session_prepare(
    backend,
    stage_batches::Function;
    owner_ref::Ref{Any} = Ref{Any}(nothing),
)
    return (executor, request, configuration, sources) -> begin
        owner = Kamerton.compute_load_training(
            backend,
            configuration,
            sources.admitted.parameters,
            sources.admitted.state;
            initialization = sources.admitted.initialization,
            last_reset_event = sources.admitted.history,
        )
        owner_ref[] = owner
        batches, ids = stage_batches(owner)
        freeze = sources.admitted.freeze
        completed = Ref(0)
        last_incoming = Ref(sources.admitted.parameters.parameter_generation_id)
        run = function (count::Int)
            last_incoming[] = owner.optimizer_state.parameter_generation_id
            res = Kamerton.compute_train_run!(
                owner,
                batches,
                freeze;
                count,
                batch_identities = ids,
            )
            completed[] = res.total_steps
            return completed[]
        end
        finish = function ()
            loss = Kamerton.compute_train_read_last_loss(owner)
            dumped = Kamerton.compute_train_dump_state(owner)
            step_record = Kamerton._runner_train_step_record(
                sources.artifacts,
                sources.ordinals[mod1(completed[], length(sources.ordinals))];
                incoming = last_incoming[].value,
                loss = Float64(loss),
                outgoing = dumped.parameter_registry.parameter_generation_id.value,
            )
            return Kamerton._runner_cyclic_train_result(
                request,
                configuration,
                sources.artifacts,
                sources.admitted,
                dumped,
                step_record,
                completed[],
            )
        end
        return (;
            work_limit = sources.cyclic_step_limit,
            allows_positive_prefix = true,
            run,
            finish,
        )
    end
end

function _stage_compute_train_session_request(fixture, limit::Int)
    base_rows = _native_train_base_rows(fixture)
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    control_bytes = Kamerton._canonical_json(
        Dict{String,Any}(
            "schema" => "kamerton.train-sequence-control/v1",
            "step_count" => limit,
        ),
    )
    rows = vcat(
        base_rows,
        _native_train_step_rows(fixture, (1, 2)),
        Any[(
            "train_sequence_control",
            protocol_json,
            "train_sequence_control.json",
            control_bytes,
        )],
    )
    return _native_train_wire_request(fixture.configuration, rows)
end

function _collect_published_files(directory::String)
    published = Dict{String,Vector{UInt8}}()
    out_dir = joinpath(directory, "out")
    if isdir(out_dir)
        for name in readdir(out_dir)
            published[name] = read(joinpath(out_dir, name))
        end
    end
    return published
end

function _exchange_delayed_session_frames(
    req_pipe,
    resp_pipe,
    request,
    limit::Int,
    run_count::Int,
    arrived::Channel,
    release::Channel;
    hold_seconds::Float64,
    read_timeout::Float64,
    ack_timeout::Float64,
    armed::Ref{Bool} = Ref(true),
)
    _write_session_frame_live(
        req_pipe,
        Dict{String,Any}(
            "kind" => "open",
            "request" =>
                Kamerton._parse_json(Vector{UInt8}(codeunits(request.canonical_json))),
            "sequence" => 0,
            "session_id" => repeat("d", 32),
            "session_work_limit" => limit,
        ),
    )
    ready = _read_session_frame_bounded(resp_pipe, read_timeout)
    ready !== nothing && ready["kind"] == "ready" || error("session failed to emit ready")
    armed[] = true
    _write_session_frame_live(
        req_pipe,
        Dict{String,Any}("kind" => "run", "sequence" => 1, "work_count" => run_count),
    )
    _take_channel_bounded(arrived, read_timeout) !== nothing ||
        error("completion sync hook never arrived")
    wait_status =
        timedwait(() -> bytesavailable(resp_pipe) > 0, hold_seconds; pollint = 0.005)
    ack_premature = (wait_status === :ok) || bytesavailable(resp_pipe) > 0
    put!(release, nothing)
    ack_frame = _read_session_frame_bounded(resp_pipe, ack_timeout)
    finish_frame = nothing
    if ack_frame !== nothing && ack_frame["kind"] == "completed"
        _write_session_frame_live(
            req_pipe,
            Dict{String,Any}("kind" => "finish", "sequence" => 2),
        )
        close(req_pipe)
        for _ = 1:4
            isopen(release) && put!(release, nothing)
        end
        finish_frame = _read_session_frame_bounded(resp_pipe, read_timeout)
    end
    return ack_premature, ack_frame, finish_frame
end

function _cleanup_session_driver(
    req_pipe,
    resp_pipe,
    arrived,
    release,
    session_task,
    bg_tasks,
)
    isopen(req_pipe) && close(req_pipe)
    isopen(release) && close(release)
    isopen(arrived) && close(arrived)
    timedwait(() -> istaskdone(session_task), 5.0; pollint = 0.005)
    exit_code = nothing
    if istaskdone(session_task)
        exit_code = try
            fetch(session_task)
        catch
            -1
        end
    end
    for t in bg_tasks
        timedwait(() -> istaskdone(t), 2.0; pollint = 0.005)
    end
    isopen(resp_pipe) && close(resp_pipe)
    return exit_code
end

function _drive_delayed_session_control(
    executor,
    request,
    payloads,
    limit::Int,
    run_count::Int,
    prepare,
    arrived::Channel,
    release::Channel;
    hold_seconds::Float64 = 0.15,
    read_timeout::Float64 = 60.0,
    ack_timeout::Float64 = 60.0,
    bg_tasks::Vector{Task} = Task[],
    armed::Ref{Bool} = Ref(true),
    run_wrapper::Function = f -> f(),
)
    commit = "0123456789abcdef0123456789abcdef01234567"
    tree = "89abcdef0123456789abcdef0123456789abcdef"
    return mktempdir() do directory
        for payload in payloads
            write(joinpath(directory, payload.reference.path), payload.bytes)
        end
        source_reference = _native_stage_source_binding(directory, commit, tree)
        req_pipe, resp_pipe = Base.BufferStream(), Base.BufferStream()
        session_task = @async cd(directory) do
            withenv(
                "KAMERTON_SOURCE_COMMIT" => commit,
                "KAMERTON_SOURCE_TREE" => tree,
                "KAMERTON_SOURCE_BINDING_REFERENCE" => source_reference,
            ) do
                run_wrapper() do
                    Kamerton._runner_session_main(
                        ["train", "--session", "--report", "out/report.json"];
                        executor,
                        input = req_pipe,
                        output = resp_pipe,
                        prepare,
                    )
                end
            end
        end
        ack_premature, ack_frame, finish_frame = false, nothing, nothing
        exit_code = nothing
        try
            ack_premature, ack_frame, finish_frame = _exchange_delayed_session_frames(
                req_pipe,
                resp_pipe,
                request,
                limit,
                run_count,
                arrived,
                release;
                hold_seconds,
                read_timeout,
                ack_timeout,
                armed,
            )
        finally
            exit_code = _cleanup_session_driver(
                req_pipe,
                resp_pipe,
                arrived,
                release,
                session_task,
                bg_tasks,
            )
        end
        return (;
            ack_premature,
            ack_frame,
            finish_frame,
            exit_code,
            published = _collect_published_files(directory),
        )
    end
end
