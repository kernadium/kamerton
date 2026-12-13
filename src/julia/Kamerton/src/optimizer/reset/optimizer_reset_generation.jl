# Engine-owned freshness identity. Exact artifact fingerprints remain a separate checkpoint
# boundary and are never reconstructed from this reset transcript.
const _OPTIMIZER_DEVICE_RESET_GENERATION_DOMAIN = "kamerton:julia_reactant:optimizer-reset-generation:v1\0"

function _optimizer_device_reset_next_generation(
    prior_parameter_generation_id::ParameterGenerationId,
    prior_update_count::UInt64,
    configuration_sha256_value::String,
    authorities::OptimizerResetAuthorityValues,
    next_ledger_sha256::String,
    slices::Tuple,
)
    digest = SHA.SHA2_256_CTX()
    SHA.update!(digest, codeunits(_OPTIMIZER_DEVICE_RESET_GENERATION_DOMAIN))
    for value in (
        prior_parameter_generation_id.value,
        configuration_sha256_value,
        authorities.action_identity_sha256,
        authorities.initialization_event_identity_sha256,
        something(authorities.policy_identity_sha256, ""),
        authorities.parameter_seed_identity,
        authorities.generation_ledger_sha256,
        next_ledger_sha256,
        String(_canonical_json(_consumed_version_projection(_NEURON_RESET_VERSION_KEYS))),
        string(prior_update_count),
        string(length(slices)),
    )
        _optimizer_device_update_digest_text!(digest, value)
    end
    for slice in slices
        selection = slice.selection
        names = slice.projection_names
        for value in (
            string(selection.coordinate.block_number),
            string(selection.coordinate.intermediate_index),
            string(selection.update_cohort_ordinal),
            string(selection.neuron_reset_generation),
            _reset_slice_sha256(names[1], slice.up_projection_row),
            _reset_slice_sha256(names[2], slice.gate_projection_row),
            _reset_slice_sha256(names[3], slice.down_projection_column),
        )
            _optimizer_device_update_digest_text!(digest, value)
        end
    end
    return ParameterGenerationId(bytes2hex(SHA.digest!(digest)))
end
