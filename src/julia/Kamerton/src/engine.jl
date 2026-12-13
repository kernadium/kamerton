include("engine/engine_types.jl")
include("engine/engine_capabilities.jl")
include("engine/engine_state.jl")
include("engine/engine_graph.jl")
include("engine/engine_prediction_owner.jl")
include("engine/engine_tensor_record.jl")

"""
    initialize(model_configuration, initialization_input)

Materialize one complete PRNG-001 parameter generation and publish its sole engine owner.
"""
function initialize(
    model_configuration::ModelConfiguration,
    initialization_input::AuthenticatedInitializationInput,
)
    parameters = initialize_parameters(model_configuration, initialization_input)
    return InitializedEngine(model_configuration, parameters, nothing, nothing, Val(:owned))
end

initialize(::Any, ::Any) = throw(
    EngineError(
        :invalid_configuration,
        "engine initialization requires one exact ModelConfiguration",
    ),
)
