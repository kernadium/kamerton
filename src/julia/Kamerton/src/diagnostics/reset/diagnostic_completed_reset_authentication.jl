function _completed_reset_require_q8_scale(scale, role)
    isfinite(scale) && scale >= 0.0f0 && !(scale == 0.0f0 && signbit(scale)) || throw(
        _completed_reset_failure(
            :snapshot_finite_domain,
            "the $role q8 scale is not canonical nonnegative binary32",
        ),
    )
end

function _completed_reset_require_ledger_entries(model, ledger, role)
    prior = nothing
    for entry in ledger.entries
        ordered =
            prior === nothing ||
            entry.block_number > prior.block_number ||
            entry.block_number == prior.block_number &&
            entry.intermediate_index > prior.intermediate_index
        ordered &&
        0 <= entry.block_number < model.block_count &&
        0 <= entry.intermediate_index < model.intermediate_width &&
        1 <= entry.reset_generation <= _COMPLETED_RESET_MAXIMUM_GENERATION || throw(
            _completed_reset_failure(
                :ledger_domain,
                "the $role reset ledger extent or domain is invalid",
            ),
        )
        prior = entry
    end
end

function _completed_reset_require_event_plan(context, event, optimizer)
    expected_seed = "0x" * lpad(string(context.parameter_seed, base = 16), 16, '0')
    event.policy_identity_sha256 == context.reset_plan.policy_identity_sha256 &&
    event.parameter_seed == expected_seed &&
    event.initialization_identity_sha256 == context.initialization_identity_sha256 &&
    context.reset_plan.configuration_sha256 == context.configuration_sha256 &&
    event.optimizer_variant_id == String(optimizer.optimizer_variant) &&
    event.optimizer_variant_id == context.before.optimizer_variant_id &&
    event.optimizer_variant_id == context.after.optimizer_variant_id || throw(
        _completed_reset_failure(
            :event_plan_binding,
            "reset event does not bind the plan, policy, seed, or optimizer",
        ),
    )
end

function _completed_reset_require_event_lineage(context, event)
    event.pre_parameter_generation_id == context.before.parameter_generation_id &&
    event.post_parameter_generation_id == context.after.parameter_generation_id &&
    event.pre_ledger_sha256 == context.before.ledger.payload_sha256 &&
    event.post_ledger_sha256 == context.after.ledger.payload_sha256 &&
    event.initialization_identity_sha256 ==
    context.before.ledger.initialization_identity_sha256 &&
    event.initialization_identity_sha256 ==
    context.after.ledger.initialization_identity_sha256 || throw(
        _completed_reset_failure(
            :event_generation_binding,
            "reset event does not bind the generations, ledgers, or lineage",
        ),
    )
end

function _completed_reset_require_event_slices(model, plan, event)
    for index in eachindex(plan.selections)
        coordinate = plan.selections[index]
        slice = event.selected_slices[index]
        slice.block_number == coordinate.block_number &&
        slice.intermediate_index == coordinate.intermediate_index &&
        0 <= slice.block_number < model.block_count &&
        0 <= slice.intermediate_index < model.intermediate_width &&
        1 <= slice.reset_generation <= _COMPLETED_RESET_MAXIMUM_GENERATION || throw(
            _completed_reset_failure(
                :event_slice_inventory,
                "reset event slice inventory disagrees with the advisory plan",
            ),
        )
        all(
            _diagnostic_is_sha256,
            (
                slice.up_projection_row_sha256,
                slice.gate_projection_row_sha256,
                slice.down_projection_column_sha256,
            ),
        ) || throw(
            _completed_reset_failure(
                :event_slice_digest,
                "reset event slice digests are not lowercase SHA-256 values",
            ),
        )
    end
end

function _completed_reset_require_finite(bits, nonnegative, role; canonical_zero = false)
    for image in bits
        value = reinterpret(Float32, image)
        isfinite(value) &&
        (!nonnegative || value >= 0.0f0) &&
        (!canonical_zero || value != 0.0f0 || !signbit(value)) || throw(
            _completed_reset_failure(
                :snapshot_finite_domain,
                "completed-reset $role payload is outside its finite domain",
            ),
        )
    end
    return nothing
end

function _completed_reset_require_q8_blocks(moment, moment_kind, element_count, role)
    codes = moment.codes.bytes
    for block_number in eachindex(moment.scales.bits)
        scale = reinterpret(Float32, moment.scales.bits[block_number])
        _completed_reset_require_q8_scale(scale, role)
        first = (block_number - 1) * _COMPLETED_RESET_Q8_BLOCK_SIZE + 1
        last = min(element_count, block_number * _COMPLETED_RESET_Q8_BLOCK_SIZE)
        block = codes[first:last]
        # Contract: OPT-STATE-001 defines the sole signed positive-zero code as 127.
        zero_code = moment_kind === :first ? UInt8(127) : UInt8(0)
        if scale == 0.0f0
            all(==(zero_code), block) || throw(
                _completed_reset_failure(
                    :snapshot_representation,
                    "the $role zero-scale q8 block lacks its canonical positive-zero image",
                ),
            )
        else
            endpoint =
                moment_kind === :first ?
                any(code -> code in (UInt8(0), UInt8(255)), block) :
                any(==(UInt8(255)), block)
            endpoint || throw(
                _completed_reset_failure(
                    :snapshot_representation,
                    "the $role nonzero q8 block lacks an exact scale endpoint",
                ),
            )
        end
    end
    return nothing
end

function _completed_reset_require_moment(
    moment,
    representation,
    element_count,
    descriptor,
    role,
    moment_kind,
)
    moment.representation_id == representation || throw(
        _completed_reset_failure(
            :snapshot_representation,
            "the $role optimizer moment representation is not admitted",
        ),
    )
    if representation == _COMPLETED_RESET_BINARY32
        moment.binary32 !== nothing &&
        moment.codes === nothing &&
        moment.scales === nothing || throw(
            _completed_reset_failure(
                :snapshot_representation,
                "the $role binary32 moment schema is incomplete",
            ),
        )
        _completed_reset_require_binary32(
            moment.binary32,
            element_count,
            "$role moment",
            :snapshot_payload,
        )
        return nothing
    end
    moment.binary32 === nothing && moment.codes !== nothing && moment.scales !== nothing ||
        throw(
            _completed_reset_failure(
                :snapshot_representation,
                "the $role blockwise-q8 moment schema is incomplete",
            ),
        )
    scale_count =
        cld(Int(descriptor.shape.checked_element_count), _COMPLETED_RESET_Q8_BLOCK_SIZE)
    _completed_reset_require_bytes(
        moment.codes,
        element_count,
        "$role moment code",
        :snapshot_payload,
    )
    _completed_reset_require_binary32(
        moment.scales,
        scale_count,
        "$role moment scale",
        :snapshot_payload,
    )
    _completed_reset_require_finite(
        moment.scales.bits,
        true,
        "moment scale";
        canonical_zero = true,
    )
    _completed_reset_require_q8_blocks(moment, moment_kind, element_count, role)
    return nothing
end

function _completed_reset_require_parameter_entry(expected, actual, variant, role)
    element_count = Int(expected.shape.checked_element_count)
    expected.name.canonical_name == actual.canonical_name &&
    expected.shape.dimensions == actual.dimensions || throw(
        _completed_reset_failure(
            :snapshot_inventory,
            "the $role snapshot inventory disagrees with the graph plan",
        ),
    )
    _completed_reset_require_binary32(
        actual.parameter,
        element_count,
        "$role parameter",
        :snapshot_payload,
    )
    _completed_reset_require_finite(actual.parameter.bits, false, "parameter")
    representation = _completed_reset_expected_representation(variant, expected)
    _completed_reset_require_moment(
        actual.first_moment,
        representation,
        element_count,
        expected,
        role,
        :first,
    )
    _completed_reset_require_moment(
        actual.second_moment,
        representation,
        element_count,
        expected,
        role,
        :second,
    )
    if representation == _COMPLETED_RESET_BINARY32
        _completed_reset_require_finite(
            actual.first_moment.binary32.bits,
            false,
            "first moment",
        )
        _completed_reset_require_finite(
            actual.second_moment.binary32.bits,
            true,
            "second moment",
        )
    end
    return nothing
end

function _completed_reset_require_products(payload, expected_count, role)
    _completed_reset_require_binary32(payload, expected_count, role, :snapshot_payload)
    for image in payload.bits
        value = reinterpret(Float32, image)
        isfinite(value) && image != UInt32(0x80000000) && 0.0f0 <= value <= 1.0f0 || throw(
            _completed_reset_failure(
                :snapshot_finite_domain,
                "the $role cohort product leaves its exact closed-unit domain",
            ),
        )
    end
    return nothing
end

function _completed_reset_require_ledger(model, ledger, role)
    _completed_reset_hash_bytes(ledger.canonical_payload) == ledger.payload_sha256 || throw(
        _completed_reset_failure(
            :snapshot_payload,
            "the $role reset ledger canonical bytes and payload digest disagree",
        ),
    )
    _diagnostic_is_sha256(ledger.initialization_identity_sha256) || throw(
        _completed_reset_failure(
            :ledger_domain,
            "the $role reset ledger lineage identity is invalid",
        ),
    )
    _completed_reset_require_ledger_entries(model, ledger, role)
    return nothing
end

function _completed_reset_require_snapshot(
    configuration,
    configuration_sha256,
    plan,
    snapshot,
    role,
)
    optimizer = configuration.optimizer_configuration
    optimizer === nothing && throw(
        _completed_reset_failure(
            :input_authentication,
            "completed-reset validation requires an optimizer configuration",
        ),
    )
    expected_variant = String(optimizer.optimizer_variant)
    snapshot.schema == _COMPLETED_RESET_SNAPSHOT_SCHEMA &&
    snapshot.configuration_sha256 == configuration_sha256 &&
    snapshot.optimizer_variant_id == expected_variant &&
    _diagnostic_is_sha256(snapshot.parameter_generation_id) &&
    length(snapshot.parameters) == length(plan) || throw(
        _completed_reset_failure(
            :snapshot_authority,
            "the $role snapshot authority or parameter inventory is inconsistent",
        ),
    )
    for index in eachindex(plan)
        _completed_reset_require_parameter_entry(
            plan[index],
            snapshot.parameters[index],
            expected_variant,
            role,
        )
    end
    cohort_count =
        Int(_completed_reset_expected_cohort_count(configuration.model_configuration))
    _completed_reset_require_products(
        snapshot.cohorts.first_beta_product,
        cohort_count,
        "$role first-beta",
    )
    _completed_reset_require_products(
        snapshot.cohorts.second_beta_product,
        cohort_count,
        "$role second-beta",
    )
    _completed_reset_require_ledger(
        configuration.model_configuration,
        snapshot.ledger,
        role,
    )
    if snapshot.last_reset_event !== nothing
        _completed_reset_hash_bytes(snapshot.last_reset_event.canonical_payload) ==
        snapshot.last_reset_event.payload_sha256 || throw(
            _completed_reset_failure(
                :snapshot_payload,
                "the $role reset event canonical bytes and payload digest disagree",
            ),
        )
    end
    return nothing
end

function _completed_reset_require_event_scalars(context)
    event = context.event
    configuration = context.configuration
    optimizer = something(configuration.optimizer_configuration)
    event.pre_parameter_generation_id != event.post_parameter_generation_id || throw(
        _completed_reset_failure(
            :event_generation_binding,
            "completed reset must change the authenticated parameter generation",
        ),
    )
    _diagnostic_is_sha256(context.expected_action_identity_sha256) &&
    event.action_identity_sha256 == context.expected_action_identity_sha256 || throw(
        _completed_reset_failure(
            :event_action_identity,
            "reset event does not bind the trusted action identity",
        ),
    )
    _completed_reset_require_event_plan(context, event, optimizer)
    _completed_reset_require_event_lineage(context, event)
    return nothing
end

function _completed_reset_require_event(context)
    _completed_reset_require_event_scalars(context)
    event = context.event
    plan = context.reset_plan
    !isempty(event.selected_slices) || throw(
        _completed_reset_failure(
            :event_plan_binding,
            "completed reset event must contain at least one selected cohort",
        ),
    )
    length(event.selected_slices) == length(plan.selections) || throw(
        _completed_reset_failure(
            :event_plan_binding,
            "reset event does not bind the plan selection inventory",
        ),
    )
    model = context.configuration.model_configuration
    distinct_cohorts = Set(slice.update_cohort_ordinal for slice in event.selected_slices)
    length(distinct_cohorts) == length(event.selected_slices) || throw(
        _completed_reset_failure(
            :event_cohort_binding,
            "completed reset event must name distinct update cohorts",
        ),
    )
    _completed_reset_require_event_slices(model, plan, event)
    _completed_reset_require_ledger_advance(context)
    _completed_reset_require_event_cohorts(context)
    return nothing
end

function _completed_reset_require_ledger_advance(context)
    expected = Dict{Tuple{Int,Int},Int}(
        (entry.block_number, entry.intermediate_index) => entry.reset_generation for
        entry in context.before.ledger.entries
    )
    for slice in context.event.selected_slices
        coordinate = (slice.block_number, slice.intermediate_index)
        prior = get(expected, coordinate, 0)
        prior < _COMPLETED_RESET_MAXIMUM_GENERATION || throw(
            _completed_reset_failure(
                :ledger_advance,
                "reset generation cannot advance past the PRNG domain",
            ),
        )
        expected[coordinate] = prior + 1
    end
    ordered = sort!(collect(expected), by = first)
    length(context.after.ledger.entries) == length(ordered) || throw(
        _completed_reset_failure(
            :ledger_advance,
            "post-reset generation ledger is not the exact selected advance",
        ),
    )
    for (actual, (coordinate, generation)) in zip(context.after.ledger.entries, ordered)
        (actual.block_number, actual.intermediate_index) == coordinate &&
        actual.reset_generation == generation || throw(
            _completed_reset_failure(
                :ledger_advance,
                "post-reset generation ledger is not the exact selected advance",
            ),
        )
    end
    return nothing
end

function _completed_reset_require_event_cohorts(context)
    generations = Dict(
        (entry.block_number, entry.intermediate_index) => entry.reset_generation for
        entry in context.after.ledger.entries
    )
    model = context.configuration.model_configuration
    for slice in context.event.selected_slices
        coordinate = (slice.block_number, slice.intermediate_index)
        slice.update_cohort_ordinal ==
        _completed_reset_intermediate_cohort(model, coordinate...) &&
        get(generations, coordinate, 0) == slice.reset_generation || throw(
            _completed_reset_failure(
                :event_cohort_binding,
                "reset event slice does not bind its cohort or reset generation",
            ),
        )
    end
    return nothing
end
