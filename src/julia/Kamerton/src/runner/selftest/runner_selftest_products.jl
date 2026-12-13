function _runner_selftest_case(context, reference)
    identity = Dict(reference.members)
    matching = filter(Dict(context.manifest.members)["cases"]) do value
        Dict(Dict(value.members)["manifest"].members)["sha256"] == identity["sha256"]
    end
    length(matching) == 1 || throw(
        RunnerError(
            :invalid_selftest_fixture,
            "selftest source case is not in retained suite",
        ),
    )
    source = _runner_selftest_json(_runner_selftest_bytes(context.shared_root, identity))
    source_bytes = _runner_selftest_bytes(context.suite_root, identity)
    _canonical_json(source) == source_bytes || throw(
        RunnerError(
            :invalid_selftest_fixture,
            "shared and golden case identities disagree",
        ),
    )
    document = Dict(source.members)
    artifacts = Dict{String,Any}()
    for value in document["artifacts"]
        artifact = Dict(value.members)
        haskey(artifacts, artifact["role"]) &&
            throw(RunnerError(:invalid_selftest_fixture, "duplicate retained case role"))
        artifacts[artifact["role"]] = artifact
    end
    return (; document, artifacts)
end

function _runner_selftest_payload(context, reference, name::String)
    document = reference isa _JsonObject ? Dict(reference.members) : reference
    bytes = _runner_selftest_bytes(context.suite_root, document)
    artifact = RunnerArtifactReference(
        name,
        document["contract_id"],
        document["media_type"],
        document["path"],
        document["byte_count"],
        document["sha256"],
    )
    return RunnerArtifactPayload(artifact, bytes)
end

function _runner_selftest_configuration(context, source, execution::ExecutionConfiguration)
    identity = source.artifacts["configuration"]
    bytes = _runner_selftest_bytes(context.suite_root, identity)
    original = validate_configuration(
        parse_configuration(
            bytes;
            expected_byte_count = length(bytes),
            expected_sha256 = identity["sha256"],
        ),
    )
    source.document["numeric_mode"] == String(execution.compute_dtype) || throw(
        RunnerError(:invalid_selftest_fixture, "case mode differs from selected route"),
    )
    return ConfigurationRecord(
        contract_id = original.contract_id,
        model_configuration = original.model_configuration,
        workload_configuration = original.workload_configuration,
        optimizer_configuration = original.optimizer_configuration,
        execution_configuration = execution,
    )
end

function _runner_selftest_optimizer_state(context, configuration, references)
    artifacts = Dict(
        name => _runner_selftest_payload(context, reference, name) for
        (name, reference) in references
    )
    descriptor_bytes = _runner_bytes(artifacts["optimizer_state"].bytes)
    descriptor = _decode_optimizer_descriptor(descriptor_bytes)
    parameters = _runner_forward_parameters(
        configuration,
        artifacts["parameters"];
        generation = descriptor.generation.value,
    )
    state = _runner_load_optimizer_state(
        configuration,
        parameters,
        artifacts,
        descriptor_bytes,
        descriptor,
    )
    return (; parameters, state, artifacts)
end

function _runner_selftest_optimizer_product(
    context,
    source,
    configuration,
    index::Int,
    executor::AbstractRunnerExecutor,
)
    prefix = "apply" * lpad(string(index), 2, '0')
    references = Tuple(
        name => source.artifacts[prefix*"_starting_"*role] for (name, role) in (
            ("parameters", "parameters"),
            ("optimizer_state", "optimizer_state"),
            ("optimizer_state_tensorpack", "optimizer_state_tensorpack"),
            ("neuron_reset_ledger", "neuron_reset_ledger"),
        )
    )
    admitted = _runner_selftest_optimizer_state(context, configuration, references)
    initialization_reference = source.artifacts["initialization_record"]
    initialization_bytes =
        _runner_selftest_bytes(context.suite_root, initialization_reference)
    initialization = decode_initialization_record(
        initialization_bytes;
        expected_byte_count = length(initialization_bytes),
        expected_sha256 = initialization_reference["sha256"],
    )
    initialization.sha256 ==
    admitted.state.neuron_reset_generation_ledger.initialization_event_identity_sha256 ||
        throw(
            RunnerError(
                :invalid_selftest_fixture,
                "apply lineage differs from initialization",
            ),
        )
    gradient_artifact = _runner_selftest_payload(
        context,
        source.artifacts[prefix*"_expected_gradient_snapshot"],
        "gradient_snapshot",
    )
    gradients = _runner_imported_gradients(
        configuration.model_configuration,
        admitted.parameters,
        gradient_artifact,
    )
    selection = _runner_selftest_payload(
        context,
        source.artifacts[prefix*"_freeze_selection"],
        "freeze_selection",
    )
    freeze = _runner_freeze_selection(configuration.model_configuration, selection)
    history = if index >= 3
        event = _runner_selftest_payload(
            context,
            source.artifacts["neuron_reset_event"],
            "last_reset_event",
        )
        _runner_last_reset_event(Dict("last_reset_event" => event))
    else
        nothing
    end
    # The retained isolated fixture supplies authenticated gradients and original graph
    # identities. The same ordinary imported-gradient execution owns the actual update.
    candidate = _runner_selftest_apply_candidate(
        executor,
        configuration;
        parameters = admitted.parameters,
        gradients,
        input_sha256 = source.artifacts["logical_input"]["sha256"],
        target_sha256 = source.artifacts["logical_target"]["sha256"],
        state = admitted.state,
        initialization,
        freeze,
        last_reset_event = history,
    )
    return (; candidate, admitted)
end

function _runner_selftest_optimizer_products(
    context,
    row,
    execution::ExecutionConfiguration,
    executor::AbstractRunnerExecutor,
)
    comparison = Dict(row["comparison"].members)
    variants = Any[]
    for value in comparison["variants"]
        variant = Dict(value.members)
        source = _runner_selftest_case(context, variant["source_case_manifest"])
        configuration = _runner_selftest_configuration(context, source, execution)
        String(configuration.optimizer_configuration.optimizer_variant) ==
        variant["optimizer_variant"] || throw(
            RunnerError(:invalid_selftest_fixture, "optimizer variant differs from case"),
        )
        products = Tuple(
            _runner_selftest_optimizer_product(
                context,
                source,
                configuration,
                index,
                executor,
            ) for index = 1:4
        )
        push!(variants, (; configuration, source, products))
    end
    return Tuple(variants)
end
