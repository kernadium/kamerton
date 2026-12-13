"""Authenticate the only declared CPU matrix implementation without selecting an alternative."""
function _runner_require_host_execution(execution::ExecutionConfiguration)
    declaration = _julia_matching_execution_declaration(execution, (:host,))
    declaration === nothing &&
        throw(CapabilityRefused("native_host_phase_requires_declared_cpu_execution"))
    return nothing
end

function _runner_declared_route(execution::ExecutionConfiguration, route::Symbol)
    declaration = only(row for row in _JULIA_EXECUTION_DECLARATIONS if row.route === route)
    declaration.training_status == "implemented" || return false
    execution.engine_id == declaration.engine &&
    execution.backend_id == declaration.backend &&
    execution.provider_id == declaration.provider || return false
    execution.configuration_id in declaration.profiles ||
        throw(ConfigurationError("unknown Julia registered configuration identifier"))
    execution.materialization_permission in declaration.permissions ||
        throw(ConfigurationError("unknown Julia authenticated materialization permission"))
    return _julia_matches_declared_execution_values(execution, declaration)
end

function _runner_declared_execution_routes(engine::String; include_not_started = false)
    rows = Any[]
    for declaration in _JULIA_EXECUTION_DECLARATIONS
        declaration.engine == engine || continue
        include_not_started || declaration.training_status == "implemented" || continue
        for profile in declaration.profiles,
            dtype in declaration.dtypes,
            permission in declaration.permissions

            push!(
                rows,
                _execution_object(
                    ExecutionConfiguration(
                        engine_id = declaration.engine,
                        backend_id = declaration.backend,
                        provider_id = declaration.provider,
                        configuration_id = profile,
                        target_id = "native",
                        device_id = declaration.device,
                        master_dtype = :fp32,
                        compute_dtype = dtype,
                        accumulation_dtype = :fp32,
                        storage_dtype = dtype,
                        materialization_permission = permission,
                    ),
                ),
            )
        end
    end
    isempty(rows) && throw(ConfigurationError("unknown Julia engine identity"))
    return sort!(rows; by = row -> String(_canonical_json(row)))
end
