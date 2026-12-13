include("configuration/configuration_types.jl")
include("configuration/configuration_codec.jl")
include("configuration/consumed_versions.jl")
include("initialization/initialization_input.jl")
include("optimizer/state/optimizer_state_compatibility.jl")
include("parameter/parameter_shapes.jl")
include("initialization/initialization_record.jl")

function _same_parameter_descriptor(
    left::ParameterShapeDescriptor,
    right::ParameterShapeDescriptor,
)
    return left.name.canonical_name == right.name.canonical_name &&
           left.shape.dimensions == right.shape.dimensions &&
           left.kind === right.kind &&
           left.graph_role === right.graph_role &&
           left.block_ordinal == right.block_ordinal
end

function _same_model_configuration(left::ModelConfiguration, right::ModelConfiguration)
    return left.input_width == right.input_width &&
           left.model_width == right.model_width &&
           left.intermediate_width == right.intermediate_width &&
           left.block_count == right.block_count &&
           left.output_width == right.output_width &&
           left.output_bias == right.output_bias &&
           reinterpret(UInt64, left.rms_epsilon) == reinterpret(UInt64, right.rms_epsilon)
end

"""Finite retained Julia profiles; workload identity remains configuration-owned.

The retained permission `none` is kept until PROTOCOL owns a closed
cross-engine vocabulary. This source declaration drives admission and roster
expansion; it is never populated from incoming requests.
"""
const _JULIA_HOST_EXECUTION_PROFILES = (
    "capability_query",
    "case1a_bf16",
    "completed_reset_test",
    "diagnostic_formula_kat",
    "fp32_diagnostic",
    "initialization_fixture",
    "initialization_test",
    "optimizer_test",
    "port_fixture",
    "backward_device_comparison",
    (
        "golden_forward_$(cell)_$(mode)" for cell in ("1a", "1b") for
        mode in ("bf16", "fp32")
    )...,
    (
        "golden_train_step_$(cell)_$(mode)" for cell in ("1-adv", "2a", "2b", "3") for
        mode in ("bf16", "fp32")
    )...,
)
const _JULIA_EXECUTION_DECLARATIONS = (
    (;
        route = :host,
        engine = "julia",
        backend = "cpu_blas",
        provider = "julia_project_owned_blas",
        device = "cpu",
        profiles = _JULIA_HOST_EXECUTION_PROFILES,
        dtypes = (:fp32, :bf16),
        permissions = ("none",),
        training_status = "implemented",
    ),
    (;
        route = :reactant,
        engine = "julia",
        backend = "reactant_xla",
        provider = "reactant_project_owned_optimizer",
        device = "gfx1151",
        profiles = ("native_resident_phase",),
        dtypes = (:bf16,),
        permissions = ("none",),
        training_status = "implemented",
    ),
    (;
        route = :reactant_cpu,
        engine = "julia",
        backend = "reactant_xla",
        provider = "reactant_project_owned_cpu_optimizer",
        device = "cpu",
        profiles = ("native_resident_phase",),
        dtypes = (:bf16,),
        permissions = ("none",),
        training_status = "implemented",
    ),
)

"""Match declaration fields without activating a route or importing an engine selector."""
function _julia_matching_execution_declaration(execution::ExecutionConfiguration, routes)
    for declaration in _JULIA_EXECUTION_DECLARATIONS
        declaration.route in routes || continue
        execution.engine_id == declaration.engine &&
        execution.backend_id == declaration.backend &&
        execution.provider_id == declaration.provider &&
        execution.configuration_id in declaration.profiles &&
        execution.materialization_permission in declaration.permissions &&
        _julia_matches_declared_execution_values(execution, declaration) || continue
        return declaration
    end
    return nothing
end

function _julia_matches_declared_execution_values(execution, declaration)
    return execution.device_id == declaration.device &&
           execution.target_id == "native" &&
           execution.master_dtype === :fp32 &&
           execution.accumulation_dtype === :fp32 &&
           execution.compute_dtype in declaration.dtypes &&
           execution.storage_dtype === execution.compute_dtype
end

"""Resolve the declared Reactant backend (`"cpu"` or `"rocm"`), or `nothing` if unmatched."""
function _julia_reactant_backend_id(execution::ExecutionConfiguration)
    declaration =
        _julia_matching_execution_declaration(execution, (:reactant, :reactant_cpu))
    declaration === nothing && return nothing
    return declaration.route === :reactant_cpu ? "cpu" : "rocm"
end
