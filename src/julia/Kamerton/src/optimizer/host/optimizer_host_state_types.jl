abstract type AbstractOptimizerMomentStorage end

"""Immutable little-endian fp32 between-step Adam moment storage."""
struct Binary32MomentStorage <: AbstractOptimizerMomentStorage
    value_storage::String

    function Binary32MomentStorage(value_storage::String, ::Val{:owned})
        ncodeunits(value_storage) % 4 == 0 || throw(
            OptimizerError(
                :state_representation_mismatch,
                "binary32 moment storage is not an integral fp32 payload",
            ),
        )
        _storage_is_finite(value_storage) || throw(
            OptimizerError(
                :nonfinite_state,
                "binary32 moment storage contains a nonfinite value",
            ),
        )
        new(value_storage)
    end
end

"""Immutable tensor-local q8 codes and little-endian fp32 block scales."""
struct BlockwiseQ8MomentStorage <: AbstractOptimizerMomentStorage
    moment_kind::Symbol
    code_storage::String
    scale_storage::String

    function BlockwiseQ8MomentStorage(
        moment_kind::Symbol,
        code_storage::String,
        scale_storage::String,
        ::Val{:owned},
    )
        moment_kind in (:first, :second) || throw(
            OptimizerError(
                :state_representation_mismatch,
                "q8 moment kind is outside the closed registry",
            ),
        )
        ncodeunits(scale_storage) % 4 == 0 || throw(
            OptimizerError(
                :state_representation_mismatch,
                "q8 scale storage is not an integral fp32 payload",
            ),
        )
        _storage_is_finite(scale_storage) || throw(
            OptimizerError(:nonfinite_state, "q8 scale storage contains a nonfinite value"),
        )
        new(moment_kind, code_storage, scale_storage)
    end
end

"""Complete first and uncentered-second moment state for one canonical parameter."""
struct OptimizerParameterMomentState
    descriptor::ParameterShapeDescriptor
    first_moment::AbstractOptimizerMomentStorage
    second_moment::AbstractOptimizerMomentStorage
end

"""Dense per-cohort beta products plus the non-correction update receipt."""
struct UpdateCohortAgeState
    first_beta_product_storage::String
    second_beta_product_storage::String
    update_count::UInt64

    function UpdateCohortAgeState(
        first_beta_product_storage::String,
        second_beta_product_storage::String,
        update_count::UInt64,
        ::Val{:owned},
    )
        ncodeunits(first_beta_product_storage) == ncodeunits(second_beta_product_storage) &&
        ncodeunits(first_beta_product_storage) % 4 == 0 || throw(
            OptimizerError(
                :cohort_product_extent_mismatch,
                "cohort beta-product payload extents disagree",
            ),
        )
        new(first_beta_product_storage, second_beta_product_storage, update_count)
    end
end

"""Complete tagged optimizer state bound to one authenticated parameter generation."""
struct OptimizerState
    optimizer_variant::Symbol
    parameter_states::Tuple{Vararg{OptimizerParameterMomentState}}
    cohort_ages::UpdateCohortAgeState
    parameter_generation_id::ParameterGenerationId

    function OptimizerState(
        optimizer_variant::Symbol,
        parameter_states::Tuple,
        cohort_ages::UpdateCohortAgeState,
        parameter_generation_id::ParameterGenerationId,
        ::Val{:owned},
    )
        optimizer_variant in (:adamw32, :hybrid_blockwise_adamw8bit) ||
            throw(OptimizerError(:optimizer_variant_mismatch, "unknown optimizer variant"))
        all(state -> state isa OptimizerParameterMomentState, parameter_states) || throw(
            OptimizerError(:state_inventory_mismatch, "invalid parameter moment state"),
        )
        new(optimizer_variant, parameter_states, cohort_ages, parameter_generation_id)
    end
end

binary32_values(storage::Binary32MomentStorage) = _float32_values(storage.value_storage)
q8_codes(storage::BlockwiseQ8MomentStorage) = Vector{UInt8}(codeunits(storage.code_storage))
q8_scales(storage::BlockwiseQ8MomentStorage) = _float32_values(storage.scale_storage)
