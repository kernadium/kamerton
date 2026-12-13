const _OPTIMIZER_COMPATIBILITY_FIELDS = (
    "projection_name",
    "model_sha256",
    "optimizer_algorithm_id",
    "optimizer_variant",
    "optimizer_state_encoding_id",
    "optimizer_state_codec_id",
    "parameter_role_assignment_id",
    "parameter_cohort_layout_id",
    "master_dtype",
    "beta_one",
    "beta_two",
    "bias_correction_freeze_reset_semantics_id",
)
const _OPTIMIZER_COMPATIBILITY_CONSTANTS = (
    "projection_name" => "optimizer_state_compatibility_sha256",
    "optimizer_algorithm_id" => "adamw_with_cohort_products_v1",
    "optimizer_state_encoding_id" => "optimizer_state_tensorpack_and_ledger_v1",
    "parameter_role_assignment_id" => "residual_swiglu_mlp_parameter_roles_v1",
    "parameter_cohort_layout_id" => "residual_swiglu_mlp_update_cohorts_v1",
    "bias_correction_freeze_reset_semantics_id" => "cohort_bias_correction_freeze_reset_v1",
)

"""Validated exact twelve-field OPT-STATE-001 compatibility projection in canonical storage."""
struct OptimizerStateCompatibility
    canonical_storage::String

    function OptimizerStateCompatibility(payload::AbstractVector{UInt8})
        1 <= length(payload) <= 707 || throw(
            ConfigurationError("optimizer compatibility exceeds its exact 707-byte bound"),
        )
        document = _closed_object(
            _parse_configuration_document(payload),
            _OPTIMIZER_COMPATIBILITY_FIELDS,
            "optimizer state compatibility",
        )
        _require_optimizer_compatibility_identity(document)
        variant = _closed_symbol(
            document["optimizer_variant"],
            (:adamw32, :hybrid_blockwise_adamw8bit),
            "optimizer compatibility variant",
        )
        expected_codec =
            variant === :adamw32 ? "fp32_moment_tensors_v1" :
            "dynamic_blockwise_q8_moment_tensors_v1"
        document["optimizer_state_codec_id"] == expected_codec &&
        document["master_dtype"] == "fp32" || throw(
            ConfigurationError(
                "optimizer compatibility codec or master dtype is unsupported",
            ),
        )
        for name in ("beta_one", "beta_two")
            value = _json_float(document[name], name)
            materialized = _optimizer_scalar(value, name, :unit_interval)
            value == materialized || throw(
                ConfigurationError("optimizer compatibility $name is not exact binary32"),
            )
        end
        new(String(Vector{UInt8}(payload)))
    end
end

optimizer_state_compatibility_bytes(value::OptimizerStateCompatibility) =
    Vector{UInt8}(codeunits(value.canonical_storage))

optimizer_state_compatibility_sha256(value::OptimizerStateCompatibility) =
    bytes2hex(sha256(codeunits(value.canonical_storage)))

function _optimizer_state_compatibility_document(value::OptimizerStateCompatibility)
    return Dict(_parse_configuration_document(codeunits(value.canonical_storage)).members)
end

function derive_optimizer_state_compatibility(configuration::ConfigurationRecord)
    optimizer = configuration.optimizer_configuration
    optimizer isa OptimizerConfiguration || throw(
        ConfigurationError("optimizer compatibility requires an optimizer configuration"),
    )
    document = Dict{String,Any}(_OPTIMIZER_COMPATIBILITY_CONSTANTS)
    merge!(
        document,
        Dict{String,Any}(
            "model_sha256" => model_sha256(configuration.model_configuration),
            "optimizer_variant" => String(optimizer.optimizer_variant),
            "optimizer_state_codec_id" =>
                optimizer.optimizer_variant === :adamw32 ? "fp32_moment_tensors_v1" :
                "dynamic_blockwise_q8_moment_tensors_v1",
            "master_dtype" => String(configuration.execution_configuration.master_dtype),
            "beta_one" => optimizer.beta_one,
            "beta_two" => optimizer.beta_two,
        ),
    )
    return OptimizerStateCompatibility(_canonical_json(document))
end

function _first_optimizer_compatibility_difference(
    source::OptimizerStateCompatibility,
    target::OptimizerStateCompatibility,
)
    left = _optimizer_state_compatibility_document(source)
    right = _optimizer_state_compatibility_document(target)
    for name in _OPTIMIZER_COMPATIBILITY_FIELDS
        left[name] == right[name] || return name
    end
    return nothing
end

function _require_optimizer_compatibility_identity(document)
    for (name, expected) in _OPTIMIZER_COMPATIBILITY_CONSTANTS
        document[name] == expected ||
            throw(ConfigurationError("optimizer compatibility $name is unsupported"))
    end
    digest = document["model_sha256"]
    digest isa String && occursin(r"^[0-9a-f]{64}\z", digest) ||
        throw(ConfigurationError("optimizer compatibility model_sha256 is malformed"))
    return nothing
end
