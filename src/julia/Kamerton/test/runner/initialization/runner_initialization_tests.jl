# Oracles: the golden objects (canonical generator, scenario seed 0x123), read and
# authenticated by digest from the repository, and canonical-reference derivations for graph-only
# records (the goldens hold no graph-only record): for the declared path below, the canonical
# current semantic-map record digests live once in the shared graph-record fixture.
function initialization_small_host_graph()
    return ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = ModelConfiguration(
            input_width = 2,
            model_width = 2,
            intermediate_width = 3,
            block_count = 1,
            output_width = 2,
            output_bias = true,
            rms_epsilon = 1.0e-6,
        ),
        workload_configuration = nothing,
        optimizer_configuration = nothing,
        execution_configuration = initialization_host_execution(:fp32),
    )
end

function initialization_host_execution(compute)
    return ExecutionConfiguration(
        engine_id = "julia",
        backend_id = "cpu_blas",
        provider_id = "julia_project_owned_blas",
        configuration_id = "initialization_test",
        target_id = "native",
        device_id = "cpu",
        master_dtype = :fp32,
        compute_dtype = compute,
        accumulation_dtype = :fp32,
        storage_dtype = compute,
        materialization_permission = "none",
    )
end

"""The golden configuration's model and optimizer under a host init execution with null workload."""
function initialization_golden_configuration(golden, compute; optimizer = true)
    bytes = golden["configuration"][1]
    record = validate_configuration(
        parse_configuration(
            bytes;
            expected_byte_count = length(bytes),
            expected_sha256 = configuration_sha256(bytes),
        ),
    )
    return ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = record.model_configuration,
        workload_configuration = nothing,
        optimizer_configuration = optimizer ? record.optimizer_configuration : nothing,
        execution_configuration = initialization_host_execution(compute),
    )
end

isdefined(@__MODULE__, :with_public_initialization_output) ||
    include("public_initialization_test_support.jl")

"""Declared paths reproduce the golden record's content-addressed references exactly."""
function initialization_golden_training_outputs(golden)
    record = initialization_members(initialization_json(golden["initialization_record"][1]))
    reference_path(name) = initialization_members(record[name])["path"]
    return (
        initialization_output("initial_parameters", reference_path("parameter_tensorpack")),
        initialization_output(
            "initial_optimizer_state_tensorpack",
            reference_path("initial_state_tensorpack_or_null"),
        ),
        initialization_output(
            "initialization_record",
            "objects/initialization_record.json",
        ),
        initialization_output(
            "initial_neuron_reset_ledger",
            "objects/initial_neuron_reset_ledger.json",
        ),
        initialization_output(
            "initial_optimizer_state",
            "objects/initial_optimizer_state.json",
        ),
    )
end

initialization_execute(request, inputs; executor = Kamerton._RunnerForwardExecutor()) =
    Kamerton._execute_runner_request(executor, request, inputs)

initialization_report(result) =
    initialization_members(initialization_json(codeunits(result.report_bytes)))
initialization_outputs(result) =
    Dict(output.reference.name => output for output in result.outputs)

function initialization_training_fixture(roster_id, case_id, numeric_mode)
    golden = initialization_golden_case(roster_id, case_id, numeric_mode)
    configuration =
        initialization_golden_configuration(golden, numeric_mode === "bf16" ? :bf16 : :fp32)
    request, inputs = initialization_request(
        configuration;
        outputs = initialization_golden_training_outputs(golden),
        output_directory = "objects",
    )
    return golden, configuration, request, inputs
end

include("runner_initialization_host_tests.jl")
