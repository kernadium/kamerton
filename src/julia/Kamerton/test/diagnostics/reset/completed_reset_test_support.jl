function completed_reset_q8_fixture_value(moment_kind, pattern, amplitude)
    fixture_value = if moment_kind === :first
        pattern == 0 ? -amplitude :
        pattern == 1 ? -0.0f0 :
        pattern == 2 ? 0.0f0 : pattern == 3 ? amplitude / 2.0f0 : amplitude
    else
        pattern == 0 ? amplitude :
        pattern == 1 ? 0.0f0 :
        pattern == 2 ? amplitude / 4.0f0 :
        pattern == 3 ? amplitude / 2.0f0 : 3.0f0 * amplitude / 4.0f0
    end
    return fixture_value
end

function completed_reset_configuration(; blockwise_q8 = false)
    return ConfigurationRecord(
        workload_configuration = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = :mean_squared_error,
        ),
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = ModelConfiguration(
            input_width = blockwise_q8 ? 64 : 2,
            model_width = blockwise_q8 ? 64 : 2,
            intermediate_width = blockwise_q8 ? 65 : 3,
            block_count = 1,
            output_width = 2,
            output_bias = false,
            rms_epsilon = 1.0e-6,
        ),
        optimizer_configuration = OptimizerConfiguration(
            variant_payload = OptimizerVariantPayload(),
            optimizer_variant = blockwise_q8 ? :hybrid_blockwise_adamw8bit : :adamw32,
            learning_rate = 0.01,
            beta_one = 0.9,
            beta_two = 0.999,
            optimizer_epsilon = 1.0e-8,
            weight_decay = 0.1,
        ),
        execution_configuration = ExecutionConfiguration(
            engine_id = "julia",
            backend_id = "cpu_blas",
            provider_id = "julia_project_owned_blas",
            configuration_id = "completed_reset_test",
            target_id = "native",
            device_id = "cpu",
            master_dtype = :fp32,
            compute_dtype = :fp32,
            accumulation_dtype = :fp32,
            storage_dtype = :fp32,
            materialization_permission = "none",
        ),
    )
end

function completed_reset_payload(values)
    bits = UInt32[reinterpret(UInt32, Float32(value)) for value in values]
    bytes = UInt8[]
    sizehint!(bytes, 4 * length(bits))
    for image in bits
        append!(bytes, UInt8[image&0xff, (image>>8)&0xff, (image>>16)&0xff, image>>24])
    end
    return CompletedResetBinary32Payload(bits, bytes2hex(sha256(bytes)))
end

completed_reset_byte_digest(bytes) = bytes2hex(sha256(UInt8.(bytes)))

completed_reset_byte_payload(bytes) =
    CompletedResetBytePayload(bytes, completed_reset_byte_digest(bytes))

function completed_reset_selected(descriptor, intermediate)
    selected = falses(Int(descriptor.shape.checked_element_count))
    if descriptor.graph_role in (:block_up_projection_weight, :block_gate_projection_weight)
        width = Int(descriptor.shape.dimensions[2])
        start = intermediate * width + 1
        selected[start:(start+width-1)] .= true
    elseif descriptor.graph_role === :block_down_projection_weight
        rows = Int(descriptor.shape.dimensions[1])
        columns = Int(descriptor.shape.dimensions[2])
        for row = 0:(rows-1)
            selected[row*columns+intermediate+1] = true
        end
    end
    return selected
end

struct CompletedResetTestSource <: AbstractCompletedResetSnapshotSource
    snapshot::CompletedResetStateSnapshot
end

Kamerton.capture_completed_reset_snapshot(value::CompletedResetTestSource) = value.snapshot

struct CompletedResetIoFailureSource <: AbstractCompletedResetSnapshotSource end

Kamerton.capture_completed_reset_snapshot(::CompletedResetIoFailureSource) =
    throw(Base.IOError("fixture snapshot capture failed", 5))

struct CompletedResetTestMaterialReplay <: AbstractCompletedResetMaterialReplay
    slices::Tuple{Vararg{CompletedResetMaterialSlice}}
end

Kamerton.replay_completed_reset_material(
    value::CompletedResetTestMaterialReplay,
    ::CompletedResetMaterialReplayRequest,
) = value.slices

struct CompletedResetTestQ8Replay <: AbstractCompletedResetQ8Replay
    requests::Vector{CompletedResetQ8ReplayRequest}
    mode::Symbol
    untouched_blocks_exact::Base.RefValue{Bool}
end

CompletedResetTestQ8Replay(; mode = :exact) =
    CompletedResetTestQ8Replay(CompletedResetQ8ReplayRequest[], mode, Ref(true))

function completed_reset_q8_moment(moment_kind, element_count)
    codes = UInt8[]
    scales = Float32[]
    sizehint!(codes, element_count)
    for first = 1:256:element_count
        last = min(first + 255, element_count)
        block_number = cld(first, 256)
        amplitude = Float32(block_number + 1) / 8.0f0
        logical = Vector{Float32}(undef, last - first + 1)
        for local_index in eachindex(logical)
            pattern = mod(local_index + block_number, 5)
            logical[local_index] =
                completed_reset_q8_fixture_value(moment_kind, pattern, amplitude)
        end
        logical[1] = moment_kind === :first ? -amplitude : amplitude
        encoded, scale = Kamerton._encode_q8_block(moment_kind, logical)
        append!(codes, encoded)
        push!(scales, scale)
    end
    return CompletedResetMomentSnapshot(
        "blockwise_q8",
        nothing,
        completed_reset_byte_payload(codes),
        completed_reset_payload(scales),
    )
end

function completed_reset_expected_q8(
    moment,
    moment_kind,
    selected_elements::AbstractVector{Bool},
)
    codes = collect(something(moment.codes).bytes)
    scales = reinterpret.(Float32, collect(something(moment.scales).bits))
    for block_number in eachindex(scales)
        first = (block_number - 1) * 256 + 1
        last = min(length(codes), block_number * 256)
        selected = selected_elements[first:last]
        any(selected) || continue
        logical = Kamerton._decode_q8_block(
            moment_kind,
            @view(codes[first:last]),
            scales[block_number],
        )
        for local_index in eachindex(logical)
            selected[local_index] && (logical[local_index] = 0.0f0)
        end
        encoded, scale = Kamerton._encode_q8_block(moment_kind, logical)
        codes[first:last] = encoded
        scales[block_number] = scale
    end
    return CompletedResetMomentSnapshot(
        "blockwise_q8",
        nothing,
        completed_reset_byte_payload(codes),
        completed_reset_payload(scales),
    )
end

Kamerton.replay_completed_reset_q8(
    value::CompletedResetTestQ8Replay,
    request::CompletedResetQ8ReplayRequest,
) = begin
    push!(value.requests, request)
    if value.mode === :wrong_representation
        return CompletedResetMomentSnapshot(
            "binary32",
            completed_reset_payload(zeros(Float32, length(request.selected_elements))),
            nothing,
            nothing,
        )
    end
    expected = completed_reset_expected_q8(
        request.before,
        request.moment_kind,
        BitVector(request.selected_elements),
    )
    before_codes = something(request.before.codes).bytes
    after_codes = something(expected.codes).bytes
    before_scales = something(request.before.scales).bits
    after_scales = something(expected.scales).bits
    for block_number in eachindex(before_scales)
        first = (block_number - 1) * 256 + 1
        last = min(length(before_codes), block_number * 256)
        any(request.selected_elements[first:last]) && continue
        value.untouched_blocks_exact[] &=
            before_codes[first:last] == after_codes[first:last] &&
            before_scales[block_number] == after_scales[block_number]
    end
    value.mode === :changed_image && any(request.selected_elements) || return expected
    codes = collect(after_codes)
    selected_index = findfirst(request.selected_elements)
    codes[selected_index] = xor(codes[selected_index], UInt8(1))
    return CompletedResetMomentSnapshot(
        "blockwise_q8",
        nothing,
        completed_reset_byte_payload(codes),
        expected.scales,
    )
end

completed_reset_before(request) = request.before.snapshot
completed_reset_after(request) = request.after.snapshot

function completed_reset_replace_request(
    request;
    configuration = request.configuration,
    reset_plan = request.reset_plan,
    expected_action = request.expected_action_identity_sha256,
    before = completed_reset_before(request),
    after = completed_reset_after(request),
    material_replay = request.material_replay,
    q8_replay = request.q8_replay,
)
    before_source =
        before isa AbstractCompletedResetSnapshotSource ? before :
        CompletedResetTestSource(before)
    after_source =
        after isa AbstractCompletedResetSnapshotSource ? after :
        CompletedResetTestSource(after)
    return CompletedResetValidationRequest(
        request.parameter_seed,
        request.initialization_identity_sha256,
        configuration,
        reset_plan,
        expected_action,
        before_source,
        after_source,
        material_replay,
        q8_replay,
    )
end

function completed_reset_replace_state(
    snapshot;
    schema = snapshot.schema,
    configuration = snapshot.configuration_sha256,
    generation = snapshot.parameter_generation_id,
    optimizer = snapshot.optimizer_variant_id,
    parameters = snapshot.parameters,
    cohorts = snapshot.cohorts,
    ledger = snapshot.ledger,
    event = snapshot.last_reset_event,
)
    return CompletedResetStateSnapshot(
        schema = schema,
        configuration_sha256 = configuration,
        parameter_generation_id = generation,
        optimizer_variant_id = optimizer,
        parameters = parameters,
        cohorts = cohorts,
        ledger = ledger,
        last_reset_event = event,
    )
end

function completed_reset_replace_event(
    event;
    action = event.action_identity_sha256,
    initialization = event.initialization_identity_sha256,
    policy = event.policy_identity_sha256,
    seed = event.parameter_seed,
    optimizer = event.optimizer_variant_id,
    slices = event.selected_slices,
    pre_generation = event.pre_parameter_generation_id,
    post_generation = event.post_parameter_generation_id,
    pre_ledger = event.pre_ledger_sha256,
    post_ledger = event.post_ledger_sha256,
    payload = event.canonical_payload,
    payload_sha = event.payload_sha256,
)
    return CompletedResetEventSnapshot(
        action_identity_sha256 = action,
        initialization_identity_sha256 = initialization,
        policy_identity_sha256 = policy,
        parameter_seed = seed,
        optimizer_variant_id = optimizer,
        selected_slices = slices,
        pre_parameter_generation_id = pre_generation,
        post_parameter_generation_id = post_generation,
        pre_ledger_sha256 = pre_ledger,
        post_ledger_sha256 = post_ledger,
        canonical_payload = payload,
        payload_sha256 = payload_sha,
    )
end

function completed_reset_replace_slice(
    slice;
    block = slice.block_number,
    intermediate = slice.intermediate_index,
    cohort = slice.update_cohort_ordinal,
    generation = slice.reset_generation,
    up_sha = slice.up_projection_row_sha256,
    gate_sha = slice.gate_projection_row_sha256,
    down_sha = slice.down_projection_column_sha256,
)
    return CompletedResetEventSliceSnapshot(
        block,
        intermediate,
        cohort,
        generation,
        up_sha,
        gate_sha,
        down_sha,
    )
end

completed_reset_replace_moment(
    moment;
    representation = moment.representation_id,
    binary32 = moment.binary32,
    codes = moment.codes,
    scales = moment.scales,
) = CompletedResetMomentSnapshot(representation, binary32, codes, scales)

function completed_reset_replace_parameter(
    parameter;
    name = parameter.canonical_name,
    dimensions = parameter.dimensions,
    values = parameter.parameter,
    first = parameter.first_moment,
    second = parameter.second_moment,
)
    return CompletedResetParameterSnapshot(name, dimensions, values, first, second)
end

function completed_reset_with_parameter(snapshot, index, parameter)
    parameters = collect(snapshot.parameters)
    parameters[index] = parameter
    return completed_reset_replace_state(snapshot; parameters = Tuple(parameters))
end

function completed_reset_with_event(request, event)
    after = completed_reset_replace_state(completed_reset_after(request); event = event)
    return completed_reset_replace_request(request; after = after)
end

function completed_reset_mutate_event(request; changes...)
    event = completed_reset_replace_event(
        something(completed_reset_after(request).last_reset_event);
        changes...,
    )
    return completed_reset_with_event(request, event)
end

function completed_reset_mutate_event_slice(request, index; changes...)
    event = something(completed_reset_after(request).last_reset_event)
    slices = collect(event.selected_slices)
    slices[index] = completed_reset_replace_slice(slices[index]; changes...)
    return completed_reset_with_event(
        request,
        completed_reset_replace_event(event; slices = Tuple(slices)),
    )
end

function completed_reset_parameter_index(request, graph_role)
    plan = plan_parameter_shapes(request.configuration.model_configuration)
    return only(findall(descriptor -> descriptor.graph_role === graph_role, plan))
end


function completed_reset_q8_parameter_index(request)
    index = findfirst(completed_reset_before(request).parameters) do parameter
        parameter.first_moment.representation_id == "blockwise_q8"
    end
    return something(index)
end

function completed_reset_mutate_payload(payload, index, value)
    values = reinterpret.(Float32, collect(payload.bits))
    values[index] = Float32(value)
    return completed_reset_payload(values)
end

function completed_reset_replay_with_up_payload(request, payload)
    slices = collect(request.material_replay.slices)
    first = slices[1]
    slices[1] = CompletedResetMaterialSlice(
        first.selection,
        payload,
        first.gate_projection_row,
        first.down_projection_column,
    )
    return CompletedResetTestMaterialReplay(Tuple(slices))
end

function completed_reset_forged_material_replay(request)
    first = request.material_replay.slices[1]
    payload = completed_reset_mutate_payload(first.up_projection_row, 1, 9.0f0)
    return completed_reset_replay_with_up_payload(request, payload)
end

function completed_reset_wrong_extent_replay(request)
    first = request.material_replay.slices[1]
    values = reinterpret.(Float32, collect(first.up_projection_row.bits))
    push!(values, 0.0f0)
    return completed_reset_replay_with_up_payload(request, completed_reset_payload(values))
end

function completed_reset_mutate_q8_scale(moment, index, value)
    scales = reinterpret.(Float32, collect(something(moment.scales).bits))
    scales[index] = Float32(value)
    return completed_reset_replace_moment(moment; scales = completed_reset_payload(scales))
end
