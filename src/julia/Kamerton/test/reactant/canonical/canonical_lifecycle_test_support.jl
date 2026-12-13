# Existing authenticated request/publication helpers; no alternate executor.
using Test: @test

function reactant_canonical_lifecycle_request(
    configuration,
    verb,
    identity,
    artifacts;
    roles = nothing,
)
    core = Kamerton
    roles =
        roles === nothing ?
        (
            verb == "train-step" ? core._RUNNER_TRAIN_STEP_OUTPUTS :
            verb == "train" ? core._RUNNER_TRAIN_OUTPUTS :
            verb == "apply-optimizer" ? core._RUNNER_APPLY_OUTPUTS :
            core._RUNNER_RESET_OUTPUTS
        ) : roles
    directory = "out/reactant-lifecycle/$identity"
    inputs = Tuple(artifacts[name] for name in sort!(collect(keys(artifacts))))
    outputs = Tuple(
        RunnerOutputDeclaration(name, kind..., "$directory/$name") for
        (name, kind) in roles
    )
    document = RunnerTestSupport.request_document(
        request_id = identity,
        verb = verb,
        output_directory = directory,
        configuration = core._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(input.reference for input in inputs),
        expected_outputs = outputs,
    )
    document["requested_execution"] =
        RunnerTestSupport.execution_document(configuration.execution_configuration)
    return parse_request(core._canonical_json(document)), inputs
end

function reactant_canonical_assert_updated_state(before, after)
    # Actual values, not generation labels: a no-op optimizer cannot satisfy these.
    @test any(
        prior.value_storage != current.value_storage for
        (prior, current) in zip(before.parameters, after.parameters)
    )
    for field in (:first_moment, :second_moment)
        @test any(
            reactant_canonical_reset_storage(getproperty(prior, field)) !=
            reactant_canonical_reset_storage(getproperty(current, field)) for
            (prior, current) in zip(
                before.state.optimizer_state.parameter_states,
                after.state.optimizer_state.parameter_states,
            )
        )
    end
    @test Kamerton._cohort_products(before.state.optimizer_state.cohort_ages) !=
          Kamerton._cohort_products(after.state.optimizer_state.cohort_ages)
end

function reactant_canonical_lifecycle_dispatch(
    configuration,
    verb,
    identity,
    artifacts;
    roles = nothing,
    report_role = "parameter_state_report",
    executor = nothing,
    expected_exit = 0,
)
    request, inputs = reactant_canonical_lifecycle_request(
        configuration,
        verb,
        identity,
        artifacts;
        roles,
    )
    # Canonical development invocation for this in-memory request, not a claim
    # that a separate CLI process or registered executable was launched.
    argv = (
        "julia",
        "src/julia/Kamerton/bin/reactant.jl",
        verb,
        "--request",
        "$identity.json",
        "--report",
        "$(request.output_directory)/report.json",
    )
    executor = something(
        executor,
        KamertonReactantHost._RunnerReactantExecutor(
            (selected, record, sources) ->
                reactant_native_port(selected, record, sources, argv),
        ),
    )
    Kamerton._runner_admit_ordinary(executor, request)
    writer = RunnerTestSupport.TestWriter()
    admitted = RunnerDispatchRequest(
        request,
        executor,
        writer;
        request_directory = ".",
        report_destination = "$(request.output_directory)/report.json",
        authenticated_inputs = inputs,
    )
    # This in-memory unit fixture uses the existing explicitly synthetic source
    # context; it is not an orchestration/acceptance source attestation.
    result = withenv(backward_source_environment()...) do
        dispatch(admitted)
    end
    result.exit_code == expected_exit && result.report_published || throw(
        RunnerError(
            :native_lifecycle_failed,
            "ordinary $verb result: " * result.report_bytes,
        ),
    )
    # A failed operation publishes only its report.
    outputs = Dict(
        declaration.name => RunnerArtifactPayload(
            declaration,
            Kamerton._runner_bytes(writer.artifacts[path]),
        ) for (declaration, path) in
        zip(request.expected_outputs, admitted.publication_plan.output_destinations) if
        expected_exit == 0
    )
    report = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            report_role,
            Kamerton._RUNNER_PROTOCOL_CONTRACT_ID,
            "application/json",
            admitted.publication_plan.report_destination,
        ),
        Kamerton._runner_bytes(result.report_bytes),
    )
    return (; request, result, outputs, report, writer)
end

reactant_tensor_roles(names) =
    Tuple(name => Kamerton._RUNNER_TENSORPACK_IDENTITY for name in names)

"""The same model and optimizer without a workload, for graph-only and reset requests."""
reactant_graph_only_configuration(configuration) = ConfigurationRecord(
    contract_id = configuration.contract_id,
    model_configuration = configuration.model_configuration,
    workload_configuration = nothing,
    optimizer_configuration = configuration.optimizer_configuration,
    execution_configuration = configuration.execution_configuration,
)

"""Forward with a cache, then backward from it: the gradients an imported apply consumes."""
function reactant_canonical_imported_gradients(configuration, initial, identity)
    forward = reactant_canonical_lifecycle_dispatch(
        configuration,
        "forward",
        "$identity-forward",
        Dict(name => initial[name] for name in ("parameters", "input", "target"));
        roles = reactant_tensor_roles(("output", "loss", "activation_cache")),
        report_role = "activation_cache_report",
    )
    cache_inputs = Dict(
        "activation_cache" => forward.outputs["activation_cache"],
        "activation_cache_report" => forward.report,
    )
    backward = reactant_canonical_lifecycle_dispatch(
        configuration,
        "backward-from-cache",
        "$identity-backward",
        merge(
            cache_inputs,
            Dict(name => initial[name] for name in ("parameters", "target")),
        );
        roles = reactant_tensor_roles(("backward_output", "gradient_snapshot")),
        report_role = "gradient_snapshot_report",
    )
    state_roles = (
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
        "freeze_selection",
    )
    apply_inputs = Dict(name => initial[name] for name in state_roles)
    apply_inputs["gradient_snapshot"] = backward.outputs["gradient_snapshot"]
    apply_inputs["gradient_snapshot_report"] = backward.report
    return (; forward, cache_inputs, backward, apply_inputs)
end
