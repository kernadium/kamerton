import Serialization
include("ordinary_trajectory_source_test_support.jl")

# Preserve incoming reference paths: predecessor reports authenticate those exact paths.
function ordinary_trajectory_cli_prepare(
    base,
    configuration,
    verb,
    identity,
    artifacts;
    roles = nothing,
)
    core = Kamerton
    request, inputs = reactant_canonical_lifecycle_request(
        configuration,
        verb,
        identity,
        artifacts;
        roles,
    )
    core._authenticate_dispatch_inputs(request, inputs)
    for payload in inputs
        path = core._runner_contained_path(
            core._runner_resolve_path(base, payload.reference.path),
            base,
            "trajectory input",
        )
        mkpath(dirname(path))
        bytes = core._runner_bytes(payload.bytes)
        if isfile(path)
            read(path) == bytes || throw(
                RunnerError(:input_digest_mismatch, "trajectory input path changed bytes"),
            )
        else
            write(path, bytes)
        end
    end
    path = joinpath(base, identity * ".json")
    ispath(path) &&
        throw(RunnerError(:invalid_request, "trajectory request already exists"))
    write(path, core._runner_bytes(request.canonical_json))
    report = core._runner_resolve_path(base, request.output_directory * "/report.json")
    arguments = [verb, "--request", path, "--report", report]
    return (;
        request,
        arguments,
        plan = RunnerPublicationPlan(
            request;
            request_directory = base,
            report_destination = report,
        ),
    )
end

function ordinary_trajectory_cli_read(
    prepared,
    exit_code;
    report_role = "parameter_state_report",
)
    core = Kamerton
    request, plan = prepared.request, prepared.plan
    report_bytes = read(plan.report_destination)
    document = Dict(core._parse_json(report_bytes).members)
    references = Tuple(
        core._runner_report_artifact(row, "trajectory output") for
        row in document["outputs"]
    )
    outputs = Tuple(
        RunnerArtifactPayload(
            reference,
            open(
                core._runner_contained_path(
                    core._runner_resolve_path(
                        dirname(prepared.arguments[3]),
                        reference.path,
                    ),
                    plan.output_directory,
                    "trajectory output",
                ),
                "r",
            ) do stream
                reference.byte_count < typemax(Int) || throw(
                    RunnerError(
                        :output_set_mismatch,
                        "trajectory output extent exceeds local indexing",
                    ),
                )
                read(stream, Int(reference.byte_count) + 1)
            end,
        ) for reference in references
    )
    result = RunnerExecutionResult(exit_code, report_bytes, outputs)
    # Stop with the original report, including observed refusals. This consumer does
    # not recreate the child's private capability authority or turn failure into evidence.
    exit_code == 0 || throw(RunnerError(:native_lifecycle_failed, result.report_bytes))
    core._authenticate_runner_result(request, result, nothing)
    # Reuse the ordinary publication validator for declared order, kinds and paths.
    core._runner_publication_writes(plan, result)
    report = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            report_role,
            core._RUNNER_PROTOCOL_CONTRACT_ID,
            "application/json",
            request.output_directory * "/report.json",
        ),
        report_bytes,
    )
    return (;
        request,
        result,
        outputs = Dict(output.reference.name => output for output in outputs),
        report,
    )
end

function ordinary_trajectory_child_command(arguments)
    request, _, _ = Kamerton._runner_ordinary_invocation(arguments)
    return reactant_child_command(arguments, reactant_request_backend(request))
end

"""
Run one ordinary request in this process through the engine's own entry, with the same request
files, report and outputs as a fresh engine process. Only the process boundary is absent.
"""
function ordinary_trajectory_in_process(arguments)
    request, _, _ = Kamerton._runner_ordinary_invocation(arguments)
    backend = reactant_request_backend(request)
    return reactant_ordinary_main(arguments; expected_backend = backend)
end

function ordinary_trajectory_cli_dispatcher(
    base,
    source;
    command_builder = ordinary_trajectory_child_command,
    in_process = false,
    processes = Set{Int}(),
)
    return function (
        configuration,
        verb,
        identity,
        artifacts;
        roles = nothing,
        report_role = "parameter_state_report",
    )
        ordinary_trajectory_source_binding() == source || throw(
            Kamerton._runner_snapshot_error("trajectory source changed between requests"),
        )
        prepared = ordinary_trajectory_cli_prepare(
            base,
            configuration,
            verb,
            identity,
            artifacts;
            roles,
        )
        exit_code = if in_process
            push!(processes, getpid())
            Base.invokelatest(ordinary_trajectory_in_process, prepared.arguments)
        else
            # Existing ordinary command selects the pinned project and native loader closure.
            command = Base.invokelatest(command_builder, prepared.arguments)
            process = run(ignorestatus(command); wait = false)
            push!(processes, getpid(process))
            wait(process)
            KamertonReactantHost._reactant_child_exitcode(process)
        end
        published = ordinary_trajectory_cli_read(prepared, exit_code; report_role)
        ordinary_trajectory_authenticate_source(
            published.request,
            Kamerton._runner_bytes(published.report.bytes),
            source,
        )
        # Successful publication cannot mutate an authenticated predecessor/input.
        Kamerton._authenticate_dispatch_inputs(
            prepared.request,
            Kamerton._runner_forward_read_inputs(prepared.request, configuration, base),
        )
        return published
    end
end

function ordinary_trajectory_cli_context(
    identity;
    command_builder = ordinary_trajectory_child_command,
    in_process = false,
)
    source = ordinary_trajectory_source_binding()
    # Keep the real request/report/output transport for subsequent evidence retention.
    base = mktempdir(
        joinpath(Kamerton._runner_repository_root(), "build");
        prefix = "julia-ordinary-trajectory-",
        cleanup = false,
    )
    println(
        "JULIA_ORDINARY_TRAJECTORY_TRANSPORT ",
        String(
            Kamerton._canonical_json(
                Dict(
                    "source_commit" => source.commit,
                    "source_tree" => source.tree,
                    "artifact_directory" => base,
                    "request_prefix" => identity,
                ),
            ),
        ),
    )
    processes = Set{Int}()
    dispatcher = ordinary_trajectory_cli_dispatcher(
        base,
        source;
        command_builder,
        in_process,
        processes,
    )
    return (; source, artifact_directory = base, dispatcher, processes)
end

"""
One source-bound run of the four-apply scenario. With `in_process = false` every request runs
in a fresh engine process, so all training state crosses a process boundary between requests.
"""
function ordinary_source_bound_trajectory(fixture, identity; in_process = false)
    context = ordinary_trajectory_cli_context(identity; in_process)
    dispatcher = context.dispatcher
    trajectory = ordinary_training_trajectory(fixture, identity; dispatcher)
    return merge(
        trajectory,
        (; context.source, context.artifact_directory, context.processes),
    )
end

"""
One source-bound run of the scenario in a child process that runs every request in one engine
process. Returns the run's repeat words and the process it ran in, for comparison with a run in
this process: the two runs then compile their programs separately.
"""
function ordinary_child_process_trajectory(roster, identity, backend)
    output = tempname()
    child = joinpath(@__DIR__, "ordinary_trajectory_child_test_support.jl")
    script =
        "append!(ARGS, " *
        repr([roster, identity, backend, output]) *
        "); include(" *
        repr(child) *
        ")"
    process =
        run(ignorestatus(KamertonReactantHost._reactant_probe_command(script, backend)))
    KamertonReactantHost._reactant_child_exitcode(process) == 0 ||
        error("the child-process trajectory run failed")
    words, processes = open(Serialization.deserialize, output)
    rm(output)
    return (; words, processes)
end

"""Whether a scenario's two runs used disjoint, non-empty sets of processes."""
ordinary_trajectory_separate_processes(first, second) =
    !isempty(first) && !isempty(second) && isdisjoint(first, second)
