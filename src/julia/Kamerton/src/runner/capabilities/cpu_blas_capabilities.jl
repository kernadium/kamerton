"""Direct OpenBLAS FP32 matrix mechanism; refuses when `sgemm_` is unavailable."""
function _cpu_blas_fp32_matrix_mechanism()
    return _cpu_blas_direct_entry_available(Float32) ? :pinned_sgemm :
           :unsupported_direct_fp32
end

function _require_cpu_blas_matrix_mechanism(mechanism::Symbol)
    mechanism === :unsupported_direct_fp32 &&
        throw(CapabilityRefused("blas_direct_input_layout_or_entry_unavailable"))
    return mechanism
end

"""Execute each distinct compute-format mechanism before marking its provider available."""
function _cpu_blas_resident_prediction_support(execution)
    rows = _runner_observe_resident_forward_rows(
        execution.engine_id;
        probe = fixture -> begin
            if fixture.configuration.execution_configuration.backend_id == "cpu_blas"
                owner = compute_load_prediction(
                    cpu_blas_backend(),
                    fixture.configuration,
                    fixture.parameters,
                )
                return _runner_resident_prediction_probe(owner, fixture)
            end
            throw(CapabilityRefused("resident_prediction_route_not_implemented"))
        end,
    )
    any(rows) do row
        row["resolved_execution"]["provider_id"] == execution.provider_id &&
            row["status"] == "implemented"
    end || throw(
        EngineError(:prediction_execution_failed, "no loaded prediction route was probed"),
    )
    return rows
end

"""CPU routes observe their host target; the scalar battery does not qualify BLAS numerics."""
function _runner_execute_capabilities(
    executor::_RunnerForwardExecutor,
    request::RunnerRequest,
    invocation::_RunnerCapabilityInvocation,
)
    execution = request.requested_execution
    _require_cpu_blas_route(execution, "capabilities")
    caps = backend_capabilities(cpu_blas_backend())
    # Use the unified CpuBlasBackend mechanism predicate (sbgemm_ or widened sgemm_ for BF16;
    # direct sgemm_ for FP32). This observation describes route availability only.
    mechanism = if execution.compute_dtype === :fp32
        _require_cpu_blas_matrix_mechanism(_cpu_blas_fp32_matrix_mechanism())
    else
        _require_cpu_blas_matrix_mechanism(caps.matrix_mechanism)
    end
    authority = RunnerCapabilityAuthority(
        execution;
        target_identity_scheme = _RUNNER_HOST_TARGET_SCHEME,
        target_identity_value = _runner_host_target_value(),
        producer_identity_sha256 = _runner_capability_producer_identity(:host, ()),
        producer_argv = _runner_capability_argv(executor, invocation),
    )
    observed_rows = _cpu_blas_resident_prediction_support(execution)
    evidence = _runner_bind_resident_forward_evidence(
        _runner_host_capability_evidence(
            execution,
            authority;
            execution_mechanism = mechanism,
            execution_threads = caps.blas_threads,
            execution_threads_basis = caps.blas_threads_basis,
            execution_kernel_set = caps.blas_kernel_set,
        ),
        execution.engine_id,
        execution.provider_id;
        observed_rows,
    )
    return _runner_capability_success(request, authority, evidence)
end

_runner_capability_failure(::_RunnerForwardExecutor, request::RunnerRequest, error) =
    _runner_capabilities_execution_failure(request, error)
