"""One engine-owned dtype capability decision without protocol representation."""
struct EducationalDataTypeCapability
    dtype::TensorDType
    type_present::Bool
    native_matrix_core_on_this_device::Union{Bool,String}
end

"""Immutable capability facts proved by the Julia educational scalar mechanism."""
struct EducationalCapabilitySnapshot
    strict_scalar_semantics_supported::Bool
    dtype_capabilities::NTuple{2,EducationalDataTypeCapability}
    runtime_topology_exposed::Bool
    vector_instruction_route_present::Bool
    software_managed_shared_memory_route_present::Bool
end

"""
    query_capabilities(execution_profile)

Return mechanism-owned facts for either admitted educational execution profile.
"""
function query_capabilities(::EducationalExecutionProfile)
    return EducationalCapabilitySnapshot(
        strict_normal_math_supported(),
        (
            EducationalDataTypeCapability(BF16, true, "not_claimed"),
            EducationalDataTypeCapability(FP32, true, "not_claimed"),
        ),
        false,
        false,
        false,
    )
end

query_capabilities(::Any) = throw(
    EngineError(
        :unsupported_execution_profile,
        "capability query requires one admitted educational execution profile",
    ),
)
