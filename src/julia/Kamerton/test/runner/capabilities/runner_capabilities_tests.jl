# Exercise ordinary OpenBLAS capabilities, including the actual executed assessment.
const CAPABILITY_SOURCE = (
    "KAMERTON_SOURCE_COMMIT" => "0123456789abcdef0123456789abcdef01234567",
    "KAMERTON_SOURCE_TREE" => "89abcdef0123456789abcdef0123456789abcdef",
)
const CAPABILITY_HOST_EXECUTION = ExecutionConfiguration(
    engine_id = "julia",
    backend_id = "cpu_blas",
    provider_id = "julia_project_owned_blas",
    configuration_id = "capability_query",
    target_id = "native",
    device_id = "cpu",
    master_dtype = :fp32,
    compute_dtype = :bf16,
    accumulation_dtype = :fp32,
    storage_dtype = :bf16,
    materialization_permission = "none",
)

"""Run the ordinary argv path in `directory`; return the exit code and the published bytes."""
function capability_run(
    request,
    directory;
    executor = Kamerton._RunnerForwardExecutor(),
    environment = CAPABILITY_SOURCE,
    operation = nothing,
)
    request_path = joinpath(directory, "request.json")
    write(request_path, request.canonical_json)
    mkpath(joinpath(directory, "out"))
    exit_code = withenv(environment...) do
        arguments = [request.verb, "--request", request_path, "--report", "out/report.json"]
        operation === nothing ? Kamerton._runner_ordinary_main(arguments; executor) :
        operation(arguments)
    end
    evidence_path = joinpath(directory, "out", "capability.json")
    return (;
        exit_code,
        report = read(joinpath(directory, "out", "report.json")),
        evidence = isfile(evidence_path) ? read(evidence_path) : nothing,
    )
end

function capability_fp16_refusal_cases()
    return (
        (;
            case_id = "$route-$field-$verb",
            execution = CAPABILITY_HOST_EXECUTION,
            field,
            verb,
            executor,
            operation = nothing,
        ) for (route, executor) in (
            ("openblas", Kamerton._RunnerForwardExecutor()),
            (
                "reactant",
                KamertonReactantHost._RunnerReactantExecutor(
                    (arguments...) -> error("FP16 reached backend"),
                ),
            ),
        ) for field in ("compute_dtype", "storage_dtype") for verb in (
            "capabilities",
            "init",
            "forward",
            "backward",
            "backward-from-cache",
            "apply-optimizer",
            "train-step",
            "train",
            "inspect",
            "reset-neurons",
            "dump-activations",
            "selftest",
        )
    )
end

capability_json(bytes) = Kamerton._parse_json(Vector{UInt8}(bytes))
capability_members(value) = Dict(value.members)

function capability_host_authority(request)
    return withenv(CAPABILITY_SOURCE...) do
        RunnerCapabilityAuthority(
            request.requested_execution;
            target_identity_scheme = "julia_machine_cpu_tuple",
            target_identity_value = String(
                Kamerton._canonical_json(Any[String(Sys.MACHINE), String(Sys.CPU_NAME)]),
            ),
            producer_identity_sha256 = Kamerton._runner_capability_producer_identity(
                :host,
                (),
            ),
            producer_argv = (
                "kamerton-engine-julia",
                "capabilities",
                "--request",
                "request.json",
                "--report",
                "out/report.json",
            ),
        )
    end
end

function capability_published_result(request, run)
    outputs =
        run.evidence === nothing ? () :
        (RunnerArtifactPayload(request.expected_outputs[1], run.evidence),)
    return RunnerExecutionResult(run.exit_code, copy(run.report), outputs)
end


include("runner_capabilities_host_tests.jl")
