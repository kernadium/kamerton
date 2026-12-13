"""The executed host route identity: this process's Sys.MACHINE and Sys.CPU_NAME, RFC 8785 encoded."""
function _runner_host_target_value()
    value = _host_target_identity_value()
    value === nothing && throw(
        RunnerError(
            :capabilities_execution_failed,
            "the executing Julia runtime exposes no machine or CPU name",
        ),
    )
    return value
end

"""
Executed required host dtype presence: binary64 1.5 through the engine's own binary32
and bfloat16 conversion cores. Generic FP16 conversion remains outside this denominator.
"""
function _runner_host_dtype_words()
    source = reinterpret(UInt64, 1.5)
    return (
        UInt64(_binary64_to_bfloat16_bits(source)),
        UInt64(_binary64_to_binary32_bits(source)),
    )
end

function _runner_host_snapshot(execution::ExecutionConfiguration)
    return query_capabilities(
        execution.compute_dtype === :bf16 ? BFLOAT16_CONFORMANCE : FP32_DIAGNOSTIC,
    )
end

"""Refuse to publish an assessment that the engine's own admitted snapshot contradicts."""
function _runner_require_host_snapshot(snapshot, strict::Bool, probes)
    snapshot.strict_scalar_semantics_supported == strict || throw(
        RunnerError(
            :capabilities_execution_failed,
            "the re-executed strict battery contradicts the admitted assessment",
        ),
    )
    for (index, row) in enumerate(snapshot.dtype_capabilities)
        lowercase(string(row.dtype)) == _RUNNER_CAPABILITY_DTYPES[index] &&
        row.type_present == probes[index]["passed"] || throw(
            RunnerError(
                :capabilities_execution_failed,
                "an executed dtype probe contradicts the engine snapshot",
            ),
        )
    end
    !snapshot.runtime_topology_exposed &&
    !snapshot.vector_instruction_route_present &&
    !snapshot.software_managed_shared_memory_route_present || throw(
        RunnerError(
            :capabilities_execution_failed,
            "the engine snapshot claims a route the scalar evidence cannot carry",
        ),
    )
    return nothing
end

"""The engine-owned host evidence document, executed in this process."""
# source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One evidence record binds executed runtime mechanism and battery assessment atomically without separate payload fragments; owner=Julia Family
function _runner_host_capability_evidence(
    execution::ExecutionConfiguration,
    authority::RunnerCapabilityAuthority;
    execution_mechanism::Union{Nothing,Symbol} = nothing,
    execution_threads::Union{Nothing,Integer} = nothing,
    execution_threads_basis::Union{Nothing,AbstractString} = nothing,
    execution_kernel_set::Union{Nothing,AbstractString} = nothing,
)
    snapshot = _runner_host_snapshot(execution)
    witnesses = _strict_math_witnesses()
    probes = _runner_dtype_probe_rows(_runner_host_dtype_words())
    strict = all(witness -> witness.passed, witnesses)
    _runner_require_host_snapshot(snapshot, strict, probes)
    device = _runner_capability_device_document(execution, authority.target_identity)
    witness_rows = _runner_strict_witness_rows(witnesses)
    fixture_identity = _runner_strict_fixture_document()
    runtime =
        "julia $(VERSION) $(Sys.MACHINE) $(Sys.CPU_NAME)" *
        " julia_threads=$(Threads.nthreads(:default))" *
        " julia_threads_basis=$(_julia_threads_basis())"
    execution_threads_basis === nothing ||
        (runtime *= " blas_threads_basis=$(execution_threads_basis)")
    execution_mechanism === nothing || (runtime *= " mechanism=$(execution_mechanism)")
    execution_threads === nothing || (runtime *= " threads=$(execution_threads)")
    execution_kernel_set === nothing ||
        (runtime *= " blas_kernel_set=$(execution_kernel_set)")
    assessment = bytes2hex(
        sha256(
            _canonical_json(
                Dict{String,Any}(
                    "battery_revision" => _RUNNER_CAPABILITY_BATTERY_REVISION,
                    "device_key" => device,
                    "executed_runtime_identity" => runtime,
                    "fixture_identity" => fixture_identity,
                    "witness_results" => witness_rows,
                ),
            ),
        ),
    )
    providers = Any[
        Dict{String,Any}(
            "predicate_id" => registration.predicate_id,
            "predicate_value" =>
                registration.predicate_kind == _RUNNER_VECTOR_ROUTE_KIND ?
                snapshot.vector_instruction_route_present :
                snapshot.software_managed_shared_memory_route_present,
        ) for registration in _runner_provider_registrations(authority)
    ]
    return Dict{String,Any}(
        "assessment_identity" => assessment,
        "battery_revision" => _RUNNER_CAPABILITY_BATTERY_REVISION,
        "device_key" => device,
        "dtype_predicates" => Any[
            Dict{String,Any}(
                "dtype" => _RUNNER_CAPABILITY_DTYPES[index],
                "type_present" => row.type_present,
                "library_accelerated" => "not_claimed",
                "native_matrix_core_on_this_device" =>
                    row.native_matrix_core_on_this_device,
            ) for (index, row) in enumerate(snapshot.dtype_capabilities)
        ],
        "dtype_probes" => probes,
        "executed_runtime_identity" => runtime,
        "fixture_identity" => fixture_identity,
        "predicate_id" =>
            _runner_require_registration(authority, nothing, _RUNNER_ENVIRONMENT_MATH_KIND).predicate_id,
        "predicate_value" => strict,
        "producer_identity_sha256" => authority.producer_identity_sha256,
        "provider_predicates" => providers,
        "schema" => _RUNNER_CAPABILITY_EVIDENCE_SCHEMA,
        "topology_queries" => Any[
            Dict{String,Any}(
                "fact_id" => fact_id,
                "query_result" => "not_exposed",
                "reason_code" => _RUNNER_NOT_EXPOSED_REASON,
            ) for fact_id in _RUNNER_TOPOLOGY_FACT_IDS
        ],
        "witness_results" => witness_rows,
    )
end
