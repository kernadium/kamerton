"""Opaque files for host selection/command controls; never loaded or called shared libraries."""
function synthetic_reactant_rocm_environment()
    directory = mktempdir()
    mkpath(joinpath(directory, "lib"))
    for name in (
        "libhsa-runtime64.so.1",
        "libamdhip64.so.7",
        "libhipblaslt.so.1",
        "librocblas.so.5",
    )
        write(joinpath(directory, "lib", name), "synthetic library role: not executable")
    end
    return Dict("ROCM_PATH" => directory)
end

"""Opaque regular file named like the CPU Reactant library for host-only metadata controls."""
function synthetic_reactant_cpu_runtime_path()
    directory = mktempdir()
    runtime_path = joinpath(directory, "libReactantExtra.so")
    write(runtime_path, "synthetic-cpu-reactant-library")
    return runtime_path
end

function reactant_runner_configuration(configuration)
    execution = runner_declared_execution("julia", "gfx1151")
    return configuration_identity_replace(configuration; execution)
end

function with_reactant_runner_environment(operation)
    previous = Base.ACTIVE_PROJECT[]
    try
        Base.ACTIVE_PROJECT[] = joinpath(
            Kamerton._runner_repository_root(),
            "src/julia/Kamerton/environments/reactant/Project.toml",
        )
        return operation()
    finally
        Base.ACTIVE_PROJECT[] = previous
    end
end

function reactant_runner_request(request, configuration)
    core = Kamerton
    document =
        Dict(core._parse_json(Vector{UInt8}(codeunits(request.canonical_json))).members)
    document["configuration"] = core._parse_json(serialize_configuration(configuration))
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    return parse_request(core._canonical_json(document))
end

reactant_cpu_test_execution() =
    runner_declared_execution("julia", "cpu"; backend = "reactant_xla")

reactant_test_routes() = filter(
    row -> row["backend_id"] == "reactant_xla",
    Kamerton._runner_declared_execution_routes("julia"),
)

function reactant_cpu_test_request()
    output = RunnerOutputDeclaration(
        "capability_evidence",
        Kamerton._RUNNER_PROTOCOL_CONTRACT_ID,
        "application/json",
        "out/cpu-control/evidence.json",
    )
    document = RunnerTestSupport.request_document(
        verb = "capabilities",
        request_id = "cpu-host-control",
        expected_outputs = (output,),
        output_directory = "out/cpu-control",
    )
    document["requested_execution"] =
        RunnerTestSupport.execution_document(reactant_cpu_test_execution())
    return parse_request(Kamerton._canonical_json(document))
end
