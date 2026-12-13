"""Only declared Reactant library owners can back a Reactant session OPEN."""
function _runner_require_reactant_session_owner(configuration)
    Kamerton._julia_matching_execution_declaration(
        configuration.execution_configuration,
        (:reactant, :reactant_cpu),
    ) !== nothing || Kamerton._runner_forward_not_implemented(
        "requested execution has no Reactant resident session owner",
    )
    return nothing
end

"""Supply the existing process identity only after the CPU adapter validates its join."""
function _runner_reactant_cpu_target_identity()
    return (;
        scheme = Kamerton._RUNNER_HOST_TARGET_SCHEME,
        value = Kamerton._runner_host_target_value(),
    )
end

_runner_reactant_cpu_target_join(ordinal, expected_target::String, runtime_path::String) =
    _reactant_cpu_target_join(
        ordinal,
        expected_target,
        _runner_reactant_cpu_target_identity,
        runtime_path,
    )

"""Shared training fields use the declared mode; matching them admits no route."""
function _runner_reactant_training_fields_match(execution)
    return execution.backend_id == "reactant_xla" &&
           execution.compute_dtype === :bf16 &&
           any(Kamerton._JULIA_EXECUTION_DECLARATIONS) do declaration
               declaration.route in (:reactant, :reactant_cpu) &&
               execution.provider_id == declaration.provider &&
               Kamerton._julia_matches_declared_execution_values(execution, declaration)
           end
end

"""Select the traced bodies by declaration; route admission stays a separate check."""
function _runner_reactant_backend(execution::ExecutionConfiguration)
    backend = Kamerton._julia_reactant_backend_id(execution)
    backend === nothing &&
        throw(CapabilityRefused("reactant_device_optimizer_backend_unsupported"))
    return backend
end
