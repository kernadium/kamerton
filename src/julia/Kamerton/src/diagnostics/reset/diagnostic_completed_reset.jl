function _completed_reset_rethrow_validation_error(error)
    error isa DiagnosticError && error.error_id !== nothing && rethrow()
    if error isa DiagnosticError ||
       error isa ArgumentError ||
       error isa BoundsError ||
       error isa EOFError ||
       error isa Base.IOError ||
       error isa InexactError ||
       error isa OverflowError
        throw(
            _completed_reset_failure(
                :input_authentication,
                "completed-reset inputs failed exact coordinate or snapshot authentication",
            ),
        )
    end
    rethrow()
end

const _COMPLETED_RESET_RULE_PREFIX = "diagnostics.completed_reset."
const _COMPLETED_RESET_FAILURE_RULES = (
    :binary32_moment_image,
    :cohort_inventory,
    :cohort_values,
    :event_action_identity,
    :event_cohort_binding,
    :event_generation_binding,
    :event_plan_binding,
    :event_slice_digest,
    :event_slice_inventory,
    :input_authentication,
    :ledger_advance,
    :ledger_domain,
    :material_replay,
    :q8_moment_image,
    :q8_moment_replay,
    :selected_parameter_material,
    :snapshot_authority,
    :snapshot_finite_domain,
    :snapshot_inventory,
    :snapshot_payload,
    :snapshot_representation,
    :untouched_parameter,
)

function _completed_reset_failure(rule::Symbol, message)
    rule in _COMPLETED_RESET_FAILURE_RULES ||
        error("completed-reset failure rule is outside the closed census")
    return DiagnosticError(
        rule,
        String(message),
        _COMPLETED_RESET_RULE_PREFIX * String(rule),
    )
end

_completed_reset_hash_bytes(bytes) = bytes2hex(sha256(collect(UInt8, bytes)))

function _completed_reset_hash_binary32(bits)
    digest = SHA.SHA2_256_CTX()
    _completed_reset_update_binary32!(digest, bits)
    return bytes2hex(SHA.digest!(digest))
end

"""Feed the exact little-endian binary32 image into either completed-reset hash domain."""
function _completed_reset_update_binary32!(digest, bits)
    encoded = Vector{UInt8}(undef, 4)
    for value in bits
        encoded[1] = UInt8(value & 0xff)
        encoded[2] = UInt8((value >> 8) & 0xff)
        encoded[3] = UInt8((value >> 16) & 0xff)
        encoded[4] = UInt8((value >> 24) & 0xff)
        SHA.update!(digest, encoded)
    end
    return nothing
end

function _completed_reset_hash_slice(parameter_name, bits)
    digest = SHA.SHA2_256_CTX()
    SHA.update!(digest, codeunits("kamerton.neuron-reset-slice/v1\0"))
    SHA.update!(digest, codeunits(parameter_name))
    SHA.update!(digest, codeunits("\0fp32\0"))
    SHA.update!(digest, codeunits(string(length(bits))))
    SHA.update!(digest, UInt8[0])
    _completed_reset_update_binary32!(digest, bits)
    return bytes2hex(SHA.digest!(digest))
end

function _completed_reset_require_binary32(payload, expected_count, role, rule)
    length(payload.bits) == expected_count &&
    _completed_reset_hash_binary32(payload.bits) == payload.sha256 || throw(
        _completed_reset_failure(
            rule,
            "the $role binary32 fields and canonical payload digest disagree",
        ),
    )
    return nothing
end

function _completed_reset_require_bytes(payload, expected_count, role, rule)
    length(payload.bytes) == expected_count &&
    _completed_reset_hash_bytes(payload.bytes) == payload.sha256 || throw(
        _completed_reset_failure(
            rule,
            "the $role byte fields and canonical payload digest disagree",
        ),
    )
    return nothing
end

function _completed_reset_expected_representation(variant, descriptor)
    uses_q8 =
        variant == "hybrid_blockwise_adamw8bit" &&
        descriptor.kind === :matrix_weight &&
        descriptor.shape.checked_element_count >= _COMPLETED_RESET_Q8_ELEMENT_THRESHOLD
    return uses_q8 ? _COMPLETED_RESET_BLOCKWISE_Q8 : _COMPLETED_RESET_BINARY32
end

function _completed_reset_expected_cohort_count(model)
    return UInt64(2) * model.model_width +
           model.block_count * (model.model_width + model.intermediate_width) +
           model.output_width
end

function _completed_reset_intermediate_cohort(model, block, intermediate)
    return model.model_width +
           UInt64(block) * (model.model_width + model.intermediate_width) +
           model.model_width +
           UInt64(intermediate)
end

function _completed_reset_selected_elements(descriptor, slices)
    selected = falses(Int(descriptor.shape.checked_element_count))
    for slice in slices
        descriptor.block_ordinal == slice.block_number || continue
        if descriptor.graph_role in
           (:block_up_projection_weight, :block_gate_projection_weight)
            width = Int(descriptor.shape.dimensions[2])
            start = slice.intermediate_index * width + 1
            selected[start:(start+width-1)] .= true
        elseif descriptor.graph_role === :block_down_projection_weight
            rows = Int(descriptor.shape.dimensions[1])
            columns = Int(descriptor.shape.dimensions[2])
            for row = 0:(rows-1)
                selected[row*columns+slice.intermediate_index+1] = true
            end
        end
    end
    return selected
end

function _completed_reset_find_parameter(plan, role, block)
    for (index, descriptor) in enumerate(plan)
        descriptor.graph_role === role && descriptor.block_ordinal == block && return index
    end
    throw(
        _completed_reset_failure(
            :selected_parameter_material,
            "reset event names a parameter slice outside the graph plan",
        ),
    )
end

function _completed_reset_capture(source, role)
    snapshot = capture_completed_reset_snapshot(source)
    snapshot isa CompletedResetStateSnapshot || throw(
        _completed_reset_failure(
            :snapshot_authority,
            "$role snapshot source returned no authenticated snapshot",
        ),
    )
    return snapshot
end

function _completed_reset_require_plan(reset_plan, model, configuration_sha256)
    try
        _diagnostic_authenticate_reset_plan(reset_plan, model)
        reset_plan.configuration_sha256 == configuration_sha256 || throw(
            DiagnosticError(
                :invalid_reset_plan,
                "diagnostic reset plan belongs to another configuration",
            ),
        )
    catch error
        error isa DiagnosticError || rethrow()
        throw(
            _completed_reset_failure(
                :input_authentication,
                "completed-reset reset plan failed advisory authority authentication",
            ),
        )
    end
    return nothing
end

include("diagnostic_completed_reset_authentication.jl")
include("diagnostic_completed_reset_material_authentication.jl")
include("diagnostic_completed_reset_postconditions.jl")

"""Independently validate every authenticated completed-reset pre/postcondition."""
function validate_completed_reset(request::CompletedResetValidationRequest)
    try
        configuration = request.configuration
        configuration_sha = configuration_sha256(serialize_configuration(configuration))
        plan = plan_parameter_shapes(configuration.model_configuration)
        _completed_reset_require_plan(
            request.reset_plan,
            configuration.model_configuration,
            configuration_sha,
        )
        before = _completed_reset_capture(request.before, "pre-reset")
        after = _completed_reset_capture(request.after, "post-reset")
        event = after.last_reset_event
        event === nothing && throw(
            _completed_reset_failure(
                :event_generation_binding,
                "post-reset snapshot does not retain a completed reset event",
            ),
        )
        context = (
            parameter_seed = request.parameter_seed,
            initialization_identity_sha256 = request.initialization_identity_sha256,
            configuration = configuration,
            configuration_sha256 = configuration_sha,
            reset_plan = request.reset_plan,
            before = before,
            after = after,
            event = event,
            expected_action_identity_sha256 = request.expected_action_identity_sha256,
            material_replay = request.material_replay,
            q8_replay = request.q8_replay,
        )
        _completed_reset_require_snapshot(
            configuration,
            configuration_sha,
            plan,
            before,
            "pre-reset",
        )
        _completed_reset_require_snapshot(
            configuration,
            configuration_sha,
            plan,
            after,
            "post-reset",
        )
        _completed_reset_require_event(context)
        material = _completed_reset_authenticate_material(context, plan)
        _completed_reset_require_parameters(context, plan, material)
        _completed_reset_require_optimizer(context, plan)
        _completed_reset_require_cohorts(context)
        return CompletedResetValidation(
            before.parameter_generation_id,
            after.parameter_generation_id,
            event.payload_sha256,
            length(request.reset_plan.selections),
        )
    catch error
        _completed_reset_rethrow_validation_error(error)
    end
end
