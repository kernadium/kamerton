const CONFIGURATION_CONTRACT_ID = "kamerton:configuration:1.0"
const _MAXIMUM_DIMENSION = UInt64(2_147_483_647)
const _MAXIMUM_BLOCK_COUNT = UInt64(100_000_000)
const _MAXIMUM_SAFE_JSON_INTEGER = big(9_007_199_254_740_991)
const _IDENTIFIER_PATTERN = r"^[a-z][a-z0-9_]*(?:[.-][a-z0-9_]+)*\z"

function _checked_unsigned(value, maximum::UInt64, role::String)
    value isa Integer && !(value isa Bool) && value >= 0 ||
        throw(ConfigurationError("$role must be an exact unsigned integer"))
    wide_value = big(value)
    wide_value <= maximum || throw(ConfigurationError("$role exceeds its closed bound"))
    return UInt64(value)
end

function _checked_dimension(value, maximum::UInt64, role::String)
    checked = _checked_unsigned(value, maximum, role)
    checked > 0 || throw(ConfigurationError("$role must be in [1,$maximum]"))
    return checked
end

function _closed_symbol(value, allowed_values::Tuple, role::String)
    candidate = if value isa Symbol
        value
    elseif value isa AbstractString
        text = String(value)
        isvalid(text) ||
            throw(ConfigurationError("$role must be a valid closed identifier"))
        Symbol(text)
    else
        throw(ConfigurationError("$role must be an exact closed identifier"))
    end
    candidate in allowed_values ||
        throw(ConfigurationError("$role is outside its closed registry"))
    return candidate
end

function _checked_product(left::UInt64, right::UInt64, role::String)
    left != 0 &&
        right > typemax(UInt64) ÷ left &&
        throw(ConfigurationError("$role overflows unsigned 64-bit arithmetic"))
    return left * right
end

function _checked_sum(left::UInt64, right::UInt64, role::String)
    right > typemax(UInt64) - left &&
        throw(ConfigurationError("$role overflows unsigned 64-bit arithmetic"))
    return left + right
end

struct ModelConfiguration
    input_width::UInt64
    model_width::UInt64
    intermediate_width::UInt64
    block_count::UInt64
    output_width::UInt64
    output_bias::Bool
    rms_epsilon::Float64

    function ModelConfiguration(;
        input_width,
        model_width,
        intermediate_width,
        block_count,
        output_width,
        output_bias,
        rms_epsilon,
    )
        checked_input = _checked_dimension(input_width, _MAXIMUM_DIMENSION, "input_width")
        checked_model = _checked_dimension(model_width, _MAXIMUM_DIMENSION, "model_width")
        checked_intermediate =
            _checked_dimension(intermediate_width, _MAXIMUM_DIMENSION, "intermediate_width")
        checked_blocks =
            _checked_dimension(block_count, _MAXIMUM_BLOCK_COUNT, "block_count")
        checked_output =
            _checked_dimension(output_width, _MAXIMUM_DIMENSION, "output_width")
        output_bias isa Bool ||
            throw(ConfigurationError("output_bias must be an exact boolean"))
        rms_epsilon isa AbstractFloat ||
            throw(ConfigurationError("rms_epsilon must be an exact finite float"))
        epsilon = Float64(rms_epsilon)
        isfinite(epsilon) && epsilon > 0.0 ||
            throw(ConfigurationError("rms_epsilon must be finite and greater than zero"))
        input_projection =
            _checked_product(checked_model, checked_input, "input projection scalar count")
        block_matrix = _checked_product(
            checked_model,
            checked_intermediate,
            "one block projection scalar count",
        )
        block_matrices =
            _checked_product(block_matrix, UInt64(3), "one block matrix scalar count")
        all_blocks = _checked_product(
            block_matrices,
            checked_blocks,
            "all block matrix scalar count",
        )
        output_projection = _checked_product(
            checked_output,
            checked_model,
            "output projection scalar count",
        )
        normalization_count = _checked_product(
            checked_model,
            checked_blocks + UInt64(1),
            "normalization scale scalar count",
        )
        total = input_projection
        for (role, count) in (
            ("block matrices", all_blocks),
            ("output projection", output_projection),
            ("normalization scales", normalization_count),
            ("output bias", output_bias ? checked_output : UInt64(0)),
        )
            total = _checked_sum(total, count, "parameter scalar count after $role")
        end
        _checked_product(total, UInt64(4), "fp32 master parameter byte count")
        new(
            checked_input,
            checked_model,
            checked_intermediate,
            checked_blocks,
            checked_output,
            output_bias,
            epsilon,
        )
    end
end

"""Batch and optional loss, separate from the model graph and initialization seed."""
struct WorkloadConfiguration
    batch_size::UInt64
    loss_identity::Union{Nothing,Symbol}

    function WorkloadConfiguration(; batch_size, loss_identity)
        batch = _checked_dimension(batch_size, _MAXIMUM_DIMENSION, "batch_size")
        loss =
            loss_identity === nothing ? nothing :
            _closed_symbol(
                loss_identity,
                (:mean_squared_error, :softmax_cross_entropy),
                "loss_identity",
            )
        new(batch, loss)
    end
end

struct OptimizerVariantPayload end

struct OptimizerConfiguration
    optimizer_variant::Symbol
    learning_rate::Float64
    beta_one::Float64
    beta_two::Float64
    optimizer_epsilon::Float64
    weight_decay::Float64
    variant_payload::OptimizerVariantPayload

    function OptimizerConfiguration(;
        optimizer_variant,
        learning_rate,
        beta_one,
        beta_two,
        optimizer_epsilon,
        weight_decay,
        variant_payload,
    )
        variant_payload isa OptimizerVariantPayload ||
            throw(ConfigurationError("variant_payload must be the empty closed record"))
        variant = _closed_symbol(
            optimizer_variant,
            (:adamw32, :hybrid_blockwise_adamw8bit),
            "optimizer_variant",
        )
        checked_learning_rate = _optimizer_scalar(learning_rate, "learning_rate", :positive)
        checked_beta_one = _optimizer_scalar(beta_one, "beta_one", :unit_interval)
        checked_beta_two = _optimizer_scalar(beta_two, "beta_two", :unit_interval)
        checked_epsilon =
            _optimizer_scalar(optimizer_epsilon, "optimizer_epsilon", :positive)
        checked_decay = _optimizer_scalar(weight_decay, "weight_decay", :nonnegative)
        decay_fraction = Float32(Float32(checked_learning_rate) * Float32(checked_decay))
        decay_fraction < 1.0f0 || throw(
            ConfigurationError("learning_rate times weight_decay must be less than one"),
        )
        new(
            variant,
            checked_learning_rate,
            checked_beta_one,
            checked_beta_two,
            checked_epsilon,
            checked_decay,
            variant_payload,
        )
    end
end

# source-exception: rules=SOURCE_COMPLEXITY; reason=Validate finite non-negative-zero binary32 rounding and closed scalar domain together; owner=Julia Family
function _optimizer_scalar(value, role::String, domain::Symbol)
    value isa AbstractFloat ||
        throw(ConfigurationError("$role must be an exact finite float"))
    rounded = Float32(value)
    isfinite(rounded) || throw(ConfigurationError("$role must be finite binary32"))
    rounded == 0.0f0 &&
        signbit(rounded) &&
        throw(ConfigurationError("$role must not be negative zero"))
    if domain === :positive
        rounded > 0.0f0 || throw(ConfigurationError("$role must be greater than zero"))
    elseif domain === :unit_interval
        0.0f0 <= rounded < 1.0f0 || throw(ConfigurationError("$role must be in [0,1)"))
    elseif domain === :nonnegative
        rounded >= 0.0f0 || throw(ConfigurationError("$role must be nonnegative"))
    else
        error("unknown internal optimizer scalar domain")
    end
    return Float64(rounded)
end

struct ExecutionConfiguration
    engine_id::String
    backend_id::String
    provider_id::String
    configuration_id::String
    target_id::String
    device_id::String
    master_dtype::Symbol
    compute_dtype::Symbol
    accumulation_dtype::Symbol
    storage_dtype::Symbol
    materialization_permission::String

    function ExecutionConfiguration(;
        engine_id,
        backend_id,
        provider_id,
        configuration_id,
        target_id,
        device_id,
        master_dtype,
        compute_dtype,
        accumulation_dtype,
        storage_dtype,
        materialization_permission,
    )
        identifiers = map(
            value -> _registered_identifier(value),
            (
                engine_id,
                backend_id,
                provider_id,
                configuration_id,
                target_id,
                device_id,
                materialization_permission,
            ),
        )
        dtypes = map(
            value ->
                _closed_symbol(value, (:fp16, :bf16, :fp32, :fp64), "execution dtype"),
            (master_dtype, compute_dtype, accumulation_dtype, storage_dtype),
        )
        dtypes[1] === :fp32 || throw(ConfigurationError("master_dtype must be fp32"))
        dtypes[2] !== :fp64 && dtypes[4] !== :fp64 ||
            throw(ConfigurationError("compute and storage dtype cannot be fp64"))
        dtypes[3] in (:fp32, :fp64) ||
            throw(ConfigurationError("accumulation_dtype must be fp32 or fp64"))
        new(
            identifiers[1],
            identifiers[2],
            identifiers[3],
            identifiers[4],
            identifiers[5],
            identifiers[6],
            dtypes[1],
            dtypes[2],
            dtypes[3],
            dtypes[4],
            identifiers[7],
        )
    end
end

function _registered_identifier(value)
    value isa AbstractString ||
        throw(ConfigurationError("execution identifier must be a string"))
    text = String(value::AbstractString)::String
    isvalid(text) && isascii(text) && occursin(_IDENTIFIER_PATTERN, text) ||
        throw(ConfigurationError("execution identifier is outside the ASCII grammar"))
    return text
end

struct ConfigurationRecord
    contract_id::String
    model_configuration::ModelConfiguration
    workload_configuration::Union{Nothing,WorkloadConfiguration}
    optimizer_configuration::Union{Nothing,OptimizerConfiguration}
    execution_configuration::ExecutionConfiguration

    function ConfigurationRecord(;
        contract_id,
        model_configuration,
        workload_configuration,
        optimizer_configuration,
        execution_configuration,
    )
        contract_id == CONFIGURATION_CONTRACT_ID ||
            throw(ConfigurationError("configuration contract_id is unsupported"))
        model_configuration isa ModelConfiguration ||
            throw(ConfigurationError("model_configuration has the wrong type"))
        (
            workload_configuration === nothing ||
            workload_configuration isa WorkloadConfiguration
        ) || throw(ConfigurationError("workload_configuration has the wrong type"))
        (
            optimizer_configuration === nothing ||
            optimizer_configuration isa OptimizerConfiguration
        ) || throw(ConfigurationError("optimizer_configuration has the wrong type"))
        execution_configuration isa ExecutionConfiguration ||
            throw(ConfigurationError("execution_configuration has the wrong type"))
        new(
            CONFIGURATION_CONTRACT_ID,
            model_configuration,
            workload_configuration,
            optimizer_configuration,
            execution_configuration,
        )
    end
end
