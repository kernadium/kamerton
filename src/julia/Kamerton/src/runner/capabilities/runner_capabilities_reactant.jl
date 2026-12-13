"""Engine-owned traced-route evidence carried inside the outer PROTOCOL capability envelope."""
const _RUNNER_REACTANT_EVIDENCE_FIELDS = (
    "assessment_identity",
    "battery_revision",
    "device_key",
    "dtype_predicates",
    "dtype_probes",
    "executed_runtime_identity",
    "fixture_identity",
    "predicate_id",
    "predicate_value",
    "producer_identity_sha256",
    "provider_predicates",
    "schema",
    "target_join",
    "topology_queries",
    "witness_results",
    "matmul_probes",
    "resident_forward_sequence",
)

function _runner_reactant_strict_record(observation)
    return Dict{String,Any}(
        "fixture_identity" => _runner_strict_fixture_document(),
        "predicate_value" => all(row -> row.passed, observation.witnesses),
        "witness_results" => _runner_strict_witness_rows(observation.witnesses),
    )
end

function _runner_reactant_capability_evidence(execution, authority, observation)
    document = merge(
        _runner_reactant_strict_record(observation),
        Dict{String,Any}(
            "schema" => _RUNNER_REACTANT_CAPABILITY_EVIDENCE_SCHEMA,
            "battery_revision" => _RUNNER_CAPABILITY_BATTERY_REVISION,
            "device_key" => _runner_capability_device_document(
                execution,
                authority.target_identity,
            ),
            "executed_runtime_identity" => observation.runtime_identity,
            "predicate_id" => _runner_require_registration(
                authority,
                nothing,
                _RUNNER_ENVIRONMENT_MATH_KIND,
            ).predicate_id,
            "producer_identity_sha256" => authority.producer_identity_sha256,
            "target_join" => observation.target_join,
            "dtype_probes" => _runner_dtype_probe_rows(observation.dtype_words),
            "dtype_predicates" => observation.dtype_predicates,
            "provider_predicates" => observation.provider_predicates,
            "topology_queries" => observation.topology_queries,
            "matmul_probes" => observation.matmul_probes,
            "resident_forward_sequence" =>
                hasproperty(observation, :resident_forward_sequence) ?
                observation.resident_forward_sequence :
                _runner_resident_forward_rows(execution.engine_id),
        ),
    )
    document["assessment_identity"] = bytes2hex(sha256(_canonical_json(document)))
    return document
end

function _runner_reactant_observation_authority(request, observation, argv)
    execution = request.requested_execution
    return RunnerCapabilityAuthority(
        execution;
        target_identity_scheme = _runner_capability_route_scheme(execution),
        target_identity_value = observation.observed ? observation.target_value : nothing,
        producer_identity_sha256 = observation.observed ?
                                   _runner_capability_producer_identity(
            :reactant,
            observation.toolchain,
        ) : nothing,
        producer_argv = argv,
    )
end

function _runner_reactant_observation_refusal(request, observation, authority)
    execution = request.requested_execution
    if !observation.observed
        return _runner_capability_refusal(
            request,
            authority,
            _RUNNER_TARGET_IDENTITY_KIND,
            observation.explanation,
        )
    end
    scheme = _runner_capability_route_scheme(execution)
    expected =
        scheme == _RUNNER_HOST_TARGET_SCHEME ? _runner_host_target_value() :
        execution.device_id
    requires_witnesses = request.verb == "capabilities"
    observation.target_value == expected &&
    (!requires_witnesses || !isempty(observation.witnesses)) || throw(
        RunnerError(
            :capabilities_execution_failed,
            "Reactant observation has another target or no strict witnesses",
        ),
    )
    _runner_require_reactant_target_join(
        _parse_json(_canonical_json(observation.target_join)),
        (scheme = scheme, value = observation.target_value),
    )
    authority.target_identity == (scheme = scheme, value = observation.target_value) ||
        throw(
            RunnerError(
                :invalid_result,
                "Reactant authority belongs to another observed target",
            ),
        )
    if requires_witnesses
        strict = Dict(
            _parse_json(_canonical_json(_runner_reactant_strict_record(observation))).members,
        )
        _runner_validate_witness_results(
            strict["witness_results"],
            strict["predicate_value"],
        )
        _runner_validate_reactant_witnesses(strict)
    end
    return nothing
end

"""Authenticate scalar evidence without confusing exact scalar bits with graph repeatability.

The scalar predicate remains the conjunction of its witnesses, including failures.
Graph admission preserves finite/store semantics and TOL conformance, not canonical
log32 bits. Repeatability discovery is unassessed until independent runs are compared.
"""
function _runner_require_reactant_observation(request, observation, authority)
    refusal = _runner_reactant_observation_refusal(request, observation, authority)
    refusal === nothing ||
        throw(_RunnerObservedCapabilityRefusal(refusal.result, refusal.authority))
    _runner_capability_nonblank(observation.runtime_identity, "Reactant executing runtime")
    probe_rows = _runner_dtype_probe_rows(observation.dtype_words)
    root = Dict{String,Any}(
        "dtype_probes" => _parse_json(_canonical_json(probe_rows)),
        "dtype_predicates" =>
            _parse_json(_canonical_json(observation.dtype_predicates)),
    )
    _runner_validate_reactant_dtype_probes(root)
    _runner_require_observed_dtype_presence(request, authority, root)
    return nothing
end

"""Only an authenticated held conversion failure can refuse an ordinary selected dtype."""
function _runner_require_observed_dtype_presence(request, authority, root)
    execution = request.requested_execution
    selected = (String(execution.compute_dtype), String(execution.storage_dtype))
    for value in root["dtype_predicates"]
        row = Dict((value::_JsonObject).members)
        dtype = row["dtype"]
        dtype in selected && row["type_present"] === false || continue
        refusal = _runner_capability_refusal(
            request,
            authority,
            "type_present",
            "The held executed conversion witness did not reproduce the selected $dtype storage bits.";
            dtype,
        )
        throw(_RunnerObservedCapabilityRefusal(refusal.result, refusal.authority))
    end
    return nothing
end

function _runner_execute_capabilities(
    executor::_RunnerReactantExecutor,
    request::RunnerRequest,
    invocation::_RunnerCapabilityInvocation,
)
    execution = request.requested_execution
    _runner_admit_reactant_execution(execution)
    observation = executor.native_port(
        request,
        nothing,
        _runner_reactant_capability_sources(request, (;)),
    )
    authority = _runner_reactant_observation_authority(
        request,
        observation,
        _runner_capability_argv(executor, invocation),
    )
    refusal = _runner_reactant_observation_refusal(request, observation, authority)
    refusal === nothing || return refusal
    return _runner_capability_success(
        request,
        authority,
        _runner_reactant_capability_evidence(execution, authority, observation),
    )
end

"""Bind existing capability operations lazily for ordinary and capability native ports."""
function _runner_reactant_capability_sources(request::RunnerRequest, sources::NamedTuple)
    owned_capability = (
        backend_id = _runner_reactant_backend(request.requested_execution),
        cpu_target_record = _runner_reactant_cpu_target_record,
        witness_expectations = _runner_reactant_witness_expectations,
        vendor_targets = _runner_reactant_vendor_targets,
        registrations = () -> _runner_reactant_capability_registrations(
            _runner_provider_route(request.requested_execution),
        ),
        loaded_artifact = _runner_loaded_artifact,
        failure = _runner_native_error,
        dtype_probe_expected = _RUNNER_DTYPE_PROBE_EXPECTED,
        capability_dtypes = _RUNNER_CAPABILITY_DTYPES,
        topology_slot_ids = _RUNNER_TOPOLOGY_SLOT_IDS,
        prediction_fixture = request.verb == "capabilities" ?
                             () ->
            _runner_prediction_support_fixture(request.requested_execution) : nothing,
    )
    return merge(sources, (; owned_capability))
end
