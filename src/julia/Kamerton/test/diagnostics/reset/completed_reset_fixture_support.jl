function completed_reset_test_replay_material(
    configuration,
    configuration_sha,
    policy,
    intermediates,
    payloads,
    slices,
)
    reset_plan = DiagnosticResetPlan(
        true,
        configuration_sha,
        "f"^64,
        policy,
        Tuple(
            DiagnosticNeuronCoordinate(0, intermediate) for intermediate in intermediates
        ),
    )
    material = Tuple(begin
        slice_payloads = payloads[slice.intermediate_index]
        CompletedResetMaterialSlice(slice, slice_payloads...)
    end for slice in slices)
    return reset_plan, material
end

function completed_reset_projection_descriptors(plan)
    roles = (
        :block_up_projection_weight,
        :block_gate_projection_weight,
        :block_down_projection_weight,
    )
    return Tuple(
        plan[only(
            findall(
                descriptor ->
                    descriptor.graph_role === role && descriptor.block_ordinal == 0,
                plan,
            ),
        )] for role in roles
    )
end

function completed_reset_material(configuration, plan, intermediates)
    width = Int(configuration.model_configuration.model_width)
    descriptors = completed_reset_projection_descriptors(plan)
    payloads_by_intermediate = Dict{Int,Any}()
    values_by_role = Dict{Tuple{Symbol,Int},Vector{Float32}}()
    slices = CompletedResetEventSliceSnapshot[]
    for (selection_index, intermediate) in enumerate(intermediates)
        offset = Float32(3 * (selection_index - 1))
        values = Tuple(fill(offset + Float32(index), width) for index = 1:3)
        payloads = Tuple(completed_reset_payload(value) for value in values)
        payloads_by_intermediate[intermediate] = payloads
        for index in eachindex(descriptors)
            values_by_role[(descriptors[index].graph_role, intermediate)] = values[index]
        end
        cohort = Kamerton._completed_reset_intermediate_cohort(
            configuration.model_configuration,
            0,
            intermediate,
        )
        digests = Tuple(
            Kamerton._reset_slice_sha256(
                descriptors[index].name.canonical_name,
                values[index],
            ) for index in eachindex(descriptors)
        )
        push!(
            slices,
            CompletedResetEventSliceSnapshot(0, intermediate, cohort, 1, digests...),
        )
    end
    return Tuple(slices), payloads_by_intermediate, values_by_role
end

function completed_reset_moment_pair(moment_kind, count, selected, uses_q8)
    before_values = fill(0.25f0, count)
    after_values = copy(before_values)
    after_values[selected] .= 0.0f0
    if uses_q8
        before = completed_reset_q8_moment(moment_kind, count)
        return before, completed_reset_expected_q8(before, moment_kind, selected)
    end
    before = CompletedResetMomentSnapshot(
        "binary32",
        completed_reset_payload(before_values),
        nothing,
        nothing,
    )
    after = CompletedResetMomentSnapshot(
        "binary32",
        completed_reset_payload(after_values),
        nothing,
        nothing,
    )
    return before, after
end

function completed_reset_parameter_pair(
    descriptor,
    parameter_index,
    intermediates,
    values_by_role;
    blockwise_q8,
    tamper_untouched,
)
    count = Int(descriptor.shape.checked_element_count)
    before_values = fill(Float32(parameter_index) / 16.0f0, count)
    after_values = copy(before_values)
    selected = falses(count)
    for intermediate in intermediates
        coordinate_selection = completed_reset_selected(descriptor, intermediate)
        selected .|= coordinate_selection
        material = get(values_by_role, (descriptor.graph_role, intermediate), nothing)
        material === nothing && continue
        material_index = 1
        for element_index in eachindex(coordinate_selection)
            coordinate_selection[element_index] || continue
            after_values[element_index] = material[material_index]
            material_index += 1
        end
    end
    tamper_untouched && parameter_index == 1 && (after_values[1] = 0.875f0)
    uses_q8 = blockwise_q8 && descriptor.kind === :matrix_weight && count >= 4096
    before_first, after_first =
        completed_reset_moment_pair(:first, count, selected, uses_q8)
    before_second, after_second =
        completed_reset_moment_pair(:second, count, selected, uses_q8)
    build(values, first, second) = CompletedResetParameterSnapshot(
        descriptor.name.canonical_name,
        descriptor.shape.dimensions,
        completed_reset_payload(values),
        first,
        second,
    )
    return build(before_values, before_first, before_second),
    build(after_values, after_first, after_second)
end

function completed_reset_parameters(
    plan,
    intermediates,
    values_by_role;
    blockwise_q8,
    tamper_untouched,
)
    before = CompletedResetParameterSnapshot[]
    after = CompletedResetParameterSnapshot[]
    for (parameter_index, descriptor) in enumerate(plan)
        pair = completed_reset_parameter_pair(
            descriptor,
            parameter_index,
            intermediates,
            values_by_role;
            blockwise_q8 = blockwise_q8,
            tamper_untouched = tamper_untouched,
        )
        push!(before, pair[1])
        push!(after, pair[2])
    end
    return Tuple(before), Tuple(after)
end

function completed_reset_cohorts(configuration, slices)
    count = Int(
        Kamerton._completed_reset_expected_cohort_count(configuration.model_configuration),
    )
    before_products = fill(0.5f0, count)
    after_products = copy(before_products)
    for slice in slices
        after_products[Int(slice.update_cohort_ordinal)+1] = 1.0f0
    end
    build(values) = CompletedResetCohortSnapshot(
        completed_reset_payload(values),
        completed_reset_payload(values),
        UInt64(4),
    )
    return build(before_products), build(after_products)
end

function completed_reset_ledgers(intermediates, lineage)
    before_bytes = UInt8[0x10]
    after_bytes = UInt8[0x11]
    before = CompletedResetLedgerSnapshot(
        lineage,
        (),
        before_bytes,
        completed_reset_byte_digest(before_bytes),
    )
    after = CompletedResetLedgerSnapshot(
        lineage,
        Tuple(
            CompletedResetLedgerEntrySnapshot(0, intermediate, 1) for
            intermediate in intermediates
        ),
        after_bytes,
        completed_reset_byte_digest(after_bytes),
    )
    return before, after
end

function completed_reset_event(
    configuration,
    slices,
    before_ledger,
    after_ledger,
    pre_generation,
    post_generation,
    lineage,
    action,
    policy,
)
    event_bytes = UInt8[0x22]
    return CompletedResetEventSnapshot(
        action_identity_sha256 = action,
        initialization_identity_sha256 = lineage,
        policy_identity_sha256 = policy,
        parameter_seed = "0x0000000000000007",
        optimizer_variant_id = String(
            something(configuration.optimizer_configuration).optimizer_variant,
        ),
        selected_slices = slices,
        pre_parameter_generation_id = pre_generation,
        post_parameter_generation_id = post_generation,
        pre_ledger_sha256 = before_ledger.payload_sha256,
        post_ledger_sha256 = after_ledger.payload_sha256,
        canonical_payload = event_bytes,
        payload_sha256 = completed_reset_byte_digest(event_bytes),
    )
end

function completed_reset_state(
    configuration_sha,
    optimizer_variant_id,
    generation,
    parameters,
    cohorts,
    ledger;
    event = nothing,
)
    return CompletedResetStateSnapshot(
        schema = "kamerton.educational-completed-reset-snapshot/v1",
        configuration_sha256 = configuration_sha,
        parameter_generation_id = generation,
        optimizer_variant_id = optimizer_variant_id,
        parameters = parameters,
        cohorts = cohorts,
        ledger = ledger,
        last_reset_event = event,
    )
end

function completed_reset_fixture(;
    tamper_untouched = false,
    unchanged_generation = false,
    blockwise_q8 = false,
    q8_replay = CompletedResetTestQ8Replay(),
)
    configuration = completed_reset_configuration(blockwise_q8 = blockwise_q8)
    configuration_sha = configuration_sha256(serialize_configuration(configuration))
    plan = plan_parameter_shapes(configuration.model_configuration)
    intermediates = blockwise_q8 ? (1, 2) : (1,)
    slices, payloads, values = completed_reset_material(configuration, plan, intermediates)
    before_parameters, after_parameters = completed_reset_parameters(
        plan,
        intermediates,
        values;
        blockwise_q8 = blockwise_q8,
        tamper_untouched = tamper_untouched,
    )
    before_cohorts, after_cohorts = completed_reset_cohorts(configuration, slices)
    initialization = test_initialization_record(
        configuration.model_configuration;
        seed = 7,
        optimizer = configuration.optimizer_configuration,
    )
    lineage, action, policy = initialization.sha256, "c"^64, "e"^64
    before_ledger, after_ledger = completed_reset_ledgers(intermediates, lineage)
    pre_generation = "1"^64
    post_generation = unchanged_generation ? pre_generation : "2"^64
    event = completed_reset_event(
        configuration,
        slices,
        before_ledger,
        after_ledger,
        pre_generation,
        post_generation,
        lineage,
        action,
        policy,
    )
    optimizer = String(something(configuration.optimizer_configuration).optimizer_variant)
    before = completed_reset_state(
        configuration_sha,
        optimizer,
        pre_generation,
        before_parameters,
        before_cohorts,
        before_ledger,
    )
    after = completed_reset_state(
        configuration_sha,
        optimizer,
        post_generation,
        after_parameters,
        after_cohorts,
        after_ledger;
        event = event,
    )
    reset_plan, material = completed_reset_test_replay_material(
        configuration,
        configuration_sha,
        policy,
        intermediates,
        payloads,
        slices,
    )
    return Kamerton._initialization_completed_reset_request(
        configuration,
        initialization,
        reset_plan,
        action,
        CompletedResetTestSource(before),
        CompletedResetTestSource(after),
        CompletedResetTestMaterialReplay(material),
        q8_replay,
    )
end
