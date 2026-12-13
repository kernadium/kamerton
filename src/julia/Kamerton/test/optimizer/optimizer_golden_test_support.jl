# Canonical golden checks shared by Julia's host and device routes: the golden reset
# inputs and their exact reproduction, and the TOL-001 selftest optimizer grading.

"""The golden case's apply-2 parameters, optimizer state and ledger under one configuration."""
function reset_golden_engine_state(configuration, model, golden)
    descriptor_bytes = golden["apply02_next_optimizer_state"]
    descriptor = Kamerton._decode_optimizer_descriptor(descriptor_bytes)
    parameter_bytes = golden["apply02_next_parameters"]
    parameters = Kamerton._registry_from_state_records(
        model,
        read_tensor_pack(
            parameter_bytes;
            expected_sha256 = bytes2hex(sha256(parameter_bytes)),
            resource_budget = Kamerton._engine_state_resource_budget(
                plan_parameter_shapes(model),
            ),
        ),
        descriptor.generation,
    )
    ledger = golden["apply02_next_neuron_reset_ledger"]
    artifact = Kamerton.OptimizerStateArtifact(
        UInt64(length(descriptor_bytes)),
        bytes2hex(sha256(descriptor_bytes)),
        descriptor.configuration_sha,
        descriptor.variant,
        descriptor.generation,
        descriptor.state_identity,
        descriptor.ledger_identity,
    )
    state = load_state(
        OptimizerStateBindings(configuration, parameters),
        OptimizerStateDump(
            String(copy(descriptor_bytes)),
            String(copy(golden["apply02_next_optimizer_state_tensorpack"])),
            String(copy(ledger)),
            artifact,
        ),
    )
    return descriptor, parameters, ledger, state
end

"""The golden case's reset inputs under its generator's authorities.

Coordinates, seed, ledger and action identity come from the retained case; the authority
binds `configuration_sha256_value`, the configuration that executes the reset.
"""
function reset_golden_inputs(golden, configuration, configuration_sha256_value)
    record = golden["initialization_record"]
    initialization = decode_initialization_record(
        record;
        expected_byte_count = length(record),
        expected_sha256 = bytes2hex(sha256(record)),
    )
    descriptor, parameters, ledger, state =
        reset_golden_engine_state(configuration, configuration.model_configuration, golden)
    event = Dict(Kamerton._parse_json(Vector{UInt8}(golden["neuron_reset_event"])).members)
    coordinates = Tuple(
        Kamerton.OptimizerResetCoordinate(
            parse(UInt64, Dict(slice.members)["block_number"]),
            parse(UInt64, Dict(slice.members)["intermediate_index"]),
        ) for slice in event["selected_slices"]
    )
    authorities = Kamerton.OptimizerResetAuthorityValues(
        configuration_identity = CONFIGURATION_CONTRACT_ID,
        configuration_sha256 = configuration_sha256_value,
        current_parameter_generation_id = descriptor.generation.value,
        parameter_seed_identity = "0x" * string(
            initialization.parameter_seed;
            base = 16,
            pad = 16,
        ),
        generation_ledger_sha256 = bytes2hex(sha256(ledger)),
        initialization_event_identity_sha256 = state.neuron_reset_generation_ledger.initialization_event_identity_sha256,
        action_identity_sha256 = event["action_identity_sha256"],
        policy_identity_sha256 = nothing,
        neuron_reset_prng_identity = Kamerton._consumed_versions()["spec_versions"]["neuron_reset_prng"],
    )
    return (; initialization, parameters, ledger, state, event, coordinates, authorities)
end

reset_differing(observed, expected) = sort([
    key for key in union(keys(observed), keys(expected)) if
    Kamerton._canonical_json(get(observed, key, nothing)) !=
    Kamerton._canonical_json(get(expected, key, nothing))
])

"""Prepare the ordinary reset request from fixed apply-2 bytes and the original reset event."""
function golden_reset_sources(golden, configuration)
    inputs = reset_golden_inputs(
        golden,
        configuration,
        configuration_sha256(serialize_configuration(configuration)),
    )
    admitted = (;
        parameters = inputs.parameters,
        state = inputs.state,
        initialization = inputs.initialization,
        history = nothing,
    )
    request = OptimizerResetRequest(
        inputs.parameters,
        inputs.state,
        inputs.coordinates,
        Vector{UInt8}(inputs.ledger),
        inputs.authorities,
    )
    return inputs, (; admitted, reset_request = request)
end

"""
Judge one route's reset of the golden apply-2 state against the golden reset state.

The parameters, optimizer state TensorPack and ledger must be the golden reset bytes,
and the event may differ from the golden event only in the route-derived post generation:
a reset of fixed persisted inputs is an exact transition under TOL-001.
"""
function assert_golden_reset_reproduced(golden, configuration, candidate, inputs)
    dump = dump_state(
        OptimizerStateBindings(configuration, candidate.parameter_registry),
        candidate.state_and_ledger,
    )
    event = Dict(
        Kamerton._parse_json(Vector{UInt8}(codeunits(candidate.event_payload))).members,
    )
    @test write_tensor_pack(Kamerton._engine_state_records(candidate.parameter_registry)) ==
          golden["reset_parameters"]
    @test Kamerton._runner_bytes(dump.state_tensorpack_storage) ==
          golden["reset_optimizer_state_tensorpack"]
    @test Kamerton._runner_bytes(dump.neuron_reset_generation_ledger_storage) ==
          golden["reset_neuron_reset_ledger"]
    @test reset_differing(event, inputs.event) == ["post_parameter_generation_id"]
    @test candidate.state_and_ledger.optimizer_state.cohort_ages.update_count ==
          inputs.state.optimizer_state.cohort_ages.update_count
    return candidate
end

"""Grade one route's selftest optimizer row; unbound route envelopes must stay NoEvidence.

Every declared variant has products; each step's beta-product words and update count equal
the golden state exactly, and its comparisons report `no_evidence` with
`unresolved_elementary_function_envelope`, naming exactly the asset's missing requirements.
"""
function assert_selftest_optimizer_no_evidence(context, row, execution, executor)
    core = Kamerton
    products = core._runner_selftest_optimizer_products(context, row, execution, executor)
    variants =
        Tuple(Dict(value.members) for value in Dict(row["comparison"].members)["variants"])
    @test length(products) == length(variants) > 0
    result = core._runner_selftest_optimizer_result(context, row, execution, executor)
    @test result["verdict"] == "no_evidence"
    observed = result["comparison_evidence"]["variants"]
    @test length(observed) == length(variants) > 0
    for (declaration, variant, product) in zip(variants, observed, products)
        @test length(variant["steps"]) == length(declaration["steps"]) > 0
        for (index, (declared, step)) in
            enumerate(zip(declaration["steps"], variant["steps"]))
            groups, asset, golden = core._runner_selftest_optimizer_step_bindings(
                context,
                product,
                Dict(declared.members),
                index,
            )
            @test asset["tolerance_decision_id"] == "TOL-001"
            # Beta products and the update count are exact (no division or square root).
            expected = golden.state.optimizer_state.cohort_ages
            observed =
                product.products[index].candidate.state_and_ledger.optimizer_state.cohort_ages
            @test observed.first_beta_product_storage == expected.first_beta_product_storage
            @test observed.second_beta_product_storage ==
                  expected.second_beta_product_storage
            @test observed.update_count == expected.update_count
            missing = Set(
                requirement.requirement_id for requirement in
                core._tolerance_requirements(asset["route_envelope_requirements"])
            )
            @test !isempty(missing)
            @test Tuple(group["group"] for group in step["groups"]) ==
                  core._RUNNER_SELFTEST_OPTIMIZER_GROUPS
            for (declaration, group) in zip(groups, step["groups"])
                @test Tuple(entry["comparison_id"] for entry in group["comparisons"]) ==
                      Tuple(
                    Dict(value.members)["comparison_id"] for
                    value in declaration["comparisons"]
                )
                for entry in group["comparisons"]
                    tolerance = entry["tolerance_result"]
                    @test tolerance["status"] == "no_evidence"
                    @test tolerance["reason_id"] ==
                          "unresolved_elementary_function_envelope"
                    @test Set(tolerance["detail_ids"]) == missing
                end
            end
        end
    end
    return result
end
