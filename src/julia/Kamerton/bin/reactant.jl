import Logging, StyledStrings
using Kamerton

if !isdefined(@__MODULE__, :KamertonReactantHost)
    if isdefined(Main, :KamertonReactantHost)
        const KamertonReactantHost = Main.KamertonReactantHost
    else
        include("../src/runner/reactant/reactant_host.jl")
    end
end

# Route-scoped Reactant child entry launched by bin/julia.jl; owns the pinned environment
# and loader settings without installing dependencies.
function reactant_native_port(
    request,
    configuration,
    sources,
    producer_argv;
    expected_backend = nothing,
    prepare_session = hasproperty(sources, :session_preparation),
)
    expected_backend === nothing ||
        KamertonReactantHost._runner_reactant_backend(request.requested_execution) ==
        expected_backend ||
        throw(
            Kamerton.RunnerError(
                Symbol(replace(request.verb, "-" => "_"), "_execution_failed"),
                "Reactant request backend differs from its selected runtime child",
            ),
        )
    KamertonReactantHost._apply_default_reactant_gpu_allocator_environment!(ENV)
    include(joinpath(@__DIR__, "reactant_import.jl"))
    return Base.invokelatest(
        reactant_loaded_native_port,
        request,
        configuration,
        sources,
        producer_argv;
        prepare_session,
    )
end

function reactant_loaded_native_port(
    request,
    configuration,
    sources,
    producer_argv;
    prepare_session = false,
)
    backend = KamertonReactantHost._runner_reactant_backend(request.requested_execution)
    Base.invokelatest(Reactant.set_default_backend, backend)
    extension = Base.get_extension(Kamerton, :KamertonReactantExt)
    extension === nothing && throw(
        Kamerton.RunnerError(
            Symbol(replace(request.verb, "-" => "_"), "_execution_failed"),
            "Reactant extension did not load",
        ),
    )
    capability_sources =
        KamertonReactantHost._runner_reactant_capability_sources(request, sources)
    if request.verb == "capabilities"
        return Base.invokelatest(
            extension._reactant_runner_capability_observation,
            request.requested_execution.device_id,
            capability_sources,
        )
    end
    observation = Base.invokelatest(
        extension._reactant_runner_ordinary_observation,
        request.requested_execution.device_id,
        capability_sources,
    )
    authority = KamertonReactantHost._runner_reactant_observation_authority(
        request,
        observation,
        producer_argv,
    )
    KamertonReactantHost._runner_require_reactant_observation(
        request,
        observation,
        authority,
    )
    prepare_session &&
        request.verb == "forward" &&
        return Base.invokelatest(
            extension._reactant_prepare_forward_session,
            request,
            configuration,
            sources,
        )
    products = Base.invokelatest(
        extension._reactant_runner_native_products,
        request.verb,
        configuration,
        sources,
    )
    return request.verb == "forward" &&
           !(hasproperty(sources, :retain_cache) && sources.retain_cache) ?
           Kamerton._runner_native_forward_payloads(request, products) : products
end

function reactant_ordinary_main(arguments; expected_backend = nothing)
    try
        argv = ("julia", "src/julia/Kamerton/bin/reactant.jl", Tuple(arguments)...)
        executor = KamertonReactantHost._RunnerReactantExecutor(
            (request, configuration, sources) -> reactant_native_port(
                request,
                configuration,
                sources,
                argv;
                expected_backend,
            ),
        )
        if "--session" in arguments
            return reactant_session_main(arguments, executor)
        end
        return Kamerton._runner_ordinary_main(arguments; executor)
    catch error
        return Kamerton._runner_entry_error(error, "reactant")
    end
end

function reactant_session_main(arguments, executor)
    return Kamerton._runner_session_process() do input, output
        Kamerton._runner_session_main(arguments; executor, input, output)
    end
end

function reactant_request_backend(request)
    Kamerton._runner_require_training_dtype(request)
    KamertonReactantHost._runner_require_reactant_execution_route(
        request.requested_execution,
    )
    return KamertonReactantHost._runner_reactant_backend(request.requested_execution)
end

function reactant_child_command(arguments, backend)
    # repr preserves every caller argument as Julia data, never executable text.
    script =
        "include(" *
        repr(@__FILE__) *
        "); exit(reactant_ordinary_main(" *
        repr(collect(arguments)) *
        "; expected_backend=" *
        repr(backend) *
        "))"
    return KamertonReactantHost._reactant_probe_command(script, backend)
end

reactant_is_parent_refusal(error) =
    error isa Kamerton.CapabilityRefused || (
        error isa Kamerton.RunnerError &&
        error.code in (:operation_not_implemented, :fp16_not_in_training_recipe)
    )

function reactant_publish_parent_failure(request, base, report, error)
    core = Kamerton
    failure =
        (error isa core.RunnerError && error.code === :fp16_not_in_training_recipe) ||
        KamertonReactantHost._runner_reactant_route(request.requested_execution) ? error :
        core.RunnerError(
            :operation_not_implemented,
            "requested execution is not an accepted Julia route (accepted routes: cpu_blas, reactant_xla on cpu or gfx1151)",
        )
    # A private runtime failure has no observed predicate authority: publish the
    # existing failed result, never manufacture an exit-five capability refusal.
    result =
        core._runner_native_execution_failure(request, failure; operation = request.verb)
    plan = core.RunnerPublicationPlan(
        request;
        request_directory = base,
        report_destination = report,
    )
    core._runner_prepare_publication_root!(plan)
    core._runner_publish_process_outcome(
        plan,
        (; result, authority = nothing),
        core.FileSystemRunnerArtifactWriter(),
    )
    return result.exit_code
end

function reactant_run_child(arguments, request, path, report, select_backend)
    command = try
        reactant_child_command(arguments, select_backend(request))
    catch error
        reactant_is_parent_refusal(error) || rethrow()
        return reactant_publish_parent_failure(request, dirname(path), report, error)
    end
    return KamertonReactantHost._reactant_child_exitcode(run(ignorestatus(command)))
end

function reactant_relay_open_session(
    arguments,
    request,
    frame,
    input,
    output,
    select_backend = reactant_request_backend,
)
    command = try
        reactant_child_command(arguments, select_backend(request))
    catch error
        reactant_is_parent_refusal(error) || rethrow()
        return reactant_publish_parent_failure(request, pwd(), String(arguments[4]), error)
    end
    # Preserve the original bounded OPEN bytes without putting a possibly large
    # request into argv. The route-scoped child's output remains the protocol pipe;
    # this parent only forwards ingress until the controller's required half-close.
    return Kamerton._runner_relay_session_child(
        command,
        frame,
        input,
        output;
        label = "Reactant",
    )
end
