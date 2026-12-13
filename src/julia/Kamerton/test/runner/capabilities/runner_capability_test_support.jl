module RunnerCapabilityTestSupport

using SHA
using Kamerton
using Main.RunnerTestSupport

import Kamerton: _canonical_json

export capability_fixture, result_with_report_mutation

const _CONTRACT_ID = "kamerton:engine_protocol:1.0"
const _EVIDENCE_SCHEMA = "kamerton.julia_capability_evidence/v1"
const _ASSESSMENT_ID = repeat("b", 64)
const _PRODUCER_ID = repeat("a", 64)
const _DTYPES = ("bf16", "fp32")
const _TOPOLOGY_FACTS = (
    "compute_unit_count",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
)

function _device_key(request::RunnerRequest)
    execution = request.requested_execution
    return Dict{String,Any}(
        "engine_id" => execution.engine_id,
        "backend_id" => execution.backend_id,
        "provider_id" => execution.provider_id,
        "device_id" => execution.device_id,
        "target_identity" => Dict(
            "scheme" => "julia_machine_cpu_tuple",
            "value" => TEST_CAPABILITY_TARGET_VALUE,
        ),
    )
end

function _predicate_value(registration)
    registration.predicate_kind in
    ("library_accelerated", "native_matrix_core_on_this_device") && return "not_claimed"
    return registration.predicate_kind == "execution_environment_strict_scalar_semantics" ||
           registration.predicate_kind == "type_present"
end

function _dtype_rows()
    return [
        Dict{String,Any}(
            "dtype" => dtype,
            "type_present" => true,
            "library_accelerated" => "not_claimed",
            "native_matrix_core_on_this_device" => "not_claimed",
        ) for dtype in _DTYPES
    ]
end

function _evidence_document(request::RunnerRequest, authority::RunnerCapabilityAuthority)
    provider_registrations = filter(authority.registrations) do registration
        registration.dtype === nothing &&
            registration.predicate_kind != "execution_environment_strict_scalar_semantics"
    end
    return Dict{String,Any}(
        "assessment_identity" => _ASSESSMENT_ID,
        "battery_revision" => "julia-strict-scalar-v1",
        "device_key" => _device_key(request),
        "dtype_predicates" => _dtype_rows(),
        "dtype_probes" => [
            Dict(
                "dtype" => dtype,
                "expected_bits" => bits,
                "observed_bits" => bits,
                "passed" => true,
            ) for
            (dtype, bits) in zip(_DTYPES, ("0000000000003fc0", "000000003fc00000"))
        ],
        "executed_runtime_identity" => "julia-test-runtime",
        "fixture_identity" => Dict(
            "byte_count" => "1",
            "schema_version" => "test-fixture-v1",
            "sha256" => repeat("c", 64),
            "source_path" => "fixtures/strict-scalar.json",
        ),
        "predicate_id" => only(
            filter(authority.registrations) do registration
                registration.predicate_kind == "execution_environment_strict_scalar_semantics"
            end,
        ).predicate_id,
        "predicate_value" => true,
        "producer_identity_sha256" => _PRODUCER_ID,
        "provider_predicates" => [
            Dict("predicate_id" => registration.predicate_id, "predicate_value" => false) for registration in provider_registrations
        ],
        "schema" => _EVIDENCE_SCHEMA,
        "topology_queries" => [
            Dict(
                "fact_id" => fact_id,
                "query_result" => "not_exposed",
                "reason_code" => "runtime_query_not_exposed",
            ) for fact_id in _TOPOLOGY_FACTS
        ],
        "witness_results" => [
            Dict(
                "expected_bits" => "0000000000000000",
                "observed_bits" => "0000000000000000",
                "passed" => true,
                "witness_id" => "test_witness",
            ),
        ],
    )
end

function _runtime_reference(artifact, device_key, pointer, query_id)
    return Dict{String,Any}(
        "provenance_class" => "runtime_query",
        "evidence_path" => artifact.path,
        "evidence_media_type" => artifact.media_type,
        "evidence_byte_count" => string(artifact.byte_count),
        "evidence_sha256" => artifact.sha256,
        "evidence_json_pointer" => pointer,
        "producer_argv" => ["julia-capability-probe"],
        "producer_exit_code" => 0,
        "producer_identity_sha256" => _PRODUCER_ID,
        "query_id" => query_id,
        "executed_device_identity" => deepcopy(device_key),
    )
end

function _compile_reference(artifact, device_key, pointer, registration, predicate_value)
    return Dict{String,Any}(
        "provenance_class" => "compile_target",
        "evidence_path" => artifact.path,
        "evidence_media_type" => artifact.media_type,
        "evidence_byte_count" => string(artifact.byte_count),
        "evidence_sha256" => artifact.sha256,
        "evidence_json_pointer" => pointer,
        "producer_argv" => ["julia-capability-probe"],
        "producer_exit_code" => 0,
        "producer_identity_sha256" => _PRODUCER_ID,
        "target_identity" => deepcopy(device_key["target_identity"]),
        "capability_predicate" => Dict(
            "predicate_id" => registration.predicate_id,
            "predicate_value" => predicate_value,
        ),
    )
end

function _predicate_pointer(registration, authority)
    registration.predicate_kind == "execution_environment_strict_scalar_semantics" &&
        return "/predicate_value"
    if registration.dtype !== nothing
        dtype_index = findfirst(==(registration.dtype), _DTYPES) - 1
        return "/dtype_predicates/$dtype_index/$(registration.predicate_kind)"
    end
    providers = filter(authority.registrations) do candidate
        candidate.dtype === nothing &&
            candidate.predicate_kind != "execution_environment_strict_scalar_semantics"
    end
    provider_index =
        findfirst(
            candidate -> candidate.predicate_id == registration.predicate_id,
            providers,
        ) - 1
    return "/provider_predicates/$provider_index/predicate_value"
end

function _evidence_reference(artifact, device_key, registration, authority)
    pointer = _predicate_pointer(registration, authority)
    predicate_value = _predicate_value(registration)
    predicate_value == "not_claimed" && return nothing
    return registration.evaluation_classification == "runtime_query" ?
           _runtime_reference(
        artifact,
        device_key,
        pointer,
        registration.predicate_kind == "execution_environment_strict_scalar_semantics" ?
        _ASSESSMENT_ID : "julia_test.runtime_query.$(registration.predicate_id)",
    ) : _compile_reference(artifact, device_key, pointer, registration, predicate_value)
end

function _predicate_rows(artifact, device_key, authority)
    return [
        merge(
            deepcopy(device_key),
            Dict{String,Any}(
                "predicate_id" => registration.predicate_id,
                "predicate_value" => _predicate_value(registration),
                "evidence_reference" =>
                    _evidence_reference(artifact, device_key, registration, authority),
            ),
            _predicate_value(registration) == "not_claimed" ?
            Dict{String,Any}(
                "missing_proof" =>
                    registration.predicate_kind == "library_accelerated" ?
                    "The selected BLAS entry has no executed library-acceleration qualification for this dtype." :
                    "No emitted-instruction or executed-counter proof establishes or excludes native matrix units for this route on the observed device.",
            ) : Dict{String,Any}(),
        ) for registration in authority.registrations
    ]
end

function _not_exposed_slot(artifact, device_key, fact_index)
    return Dict{String,Any}(
        "slot_state" => "not_exposed",
        "reason_code" => "runtime_query_not_exposed",
        "non_exposure_evidence" => _runtime_reference(
            artifact,
            device_key,
            "/topology_queries/$fact_index/query_result",
            "julia_test.runtime_query.topology.$(_TOPOLOGY_FACTS[fact_index + 1])",
        ),
    )
end

function _not_applicable_slot(authority, predicate_kind)
    registration = only(filter(authority.registrations) do candidate
        candidate.dtype === nothing && candidate.predicate_kind == predicate_kind
    end)
    return Dict{String,Any}(
        "slot_state" => "not_applicable",
        "reason_code" => registration.unsupported_reason_code,
        "route_predicate" =>
            Dict("predicate_id" => registration.predicate_id, "predicate_value" => false),
    )
end

function _topology(artifact, device_key, authority)
    cache_level(first_index) = Dict(
        "capacity" => _not_exposed_slot(artifact, device_key, first_index),
        "line_size" => _not_exposed_slot(artifact, device_key, first_index + 1),
    )
    return Dict{String,Any}(
        "compute_unit_count" => _not_exposed_slot(artifact, device_key, 0),
        "wave_width" => _not_applicable_slot(authority, "vector_instruction_route_present"),
        "cache_hierarchy" =>
            Dict("l1" => cache_level(1), "l2" => cache_level(3), "llc" => cache_level(5)),
        "shared_memory_size" =>
            _not_applicable_slot(authority, "software_managed_shared_memory_route_present"),
    )
end

function _capability_result(request, artifact, authority)
    device_key = _device_key(request)
    device_row = merge(
        deepcopy(device_key),
        Dict{String,Any}(
            "topology" => _topology(artifact, device_key, authority),
            "dtype_capabilities" => _dtype_rows(),
            "instruction_routes" => Any[],
        ),
    )
    return Dict{String,Any}(
        "dtype_denominator_id" => _CONTRACT_ID,
        "selftest_fixture_roster_sha256" =>
            Kamerton._runner_selftest_roster_sha256(request.requested_execution.engine_id),
        "device_rows" => [device_row],
        "predicate_rows" => _predicate_rows(artifact, device_key, authority),
        "training_state_residency" => Kamerton._runner_training_state_residency(
            request.requested_execution.engine_id,
        ),
        "repeatability" =>
            Kamerton._runner_repeatability(request.requested_execution.engine_id),
    )
end

function capability_fixture(; request_id = "capability-valid")
    output = RunnerOutputDeclaration(
        "capability_evidence",
        _CONTRACT_ID,
        "application/json",
        "out/capability.json",
    )
    request = make_request(
        engine_id = "julia",
        request_id = request_id,
        verb = "capabilities",
        expected_outputs = (output,),
    )
    authority = test_capability_authority(request.requested_execution)
    evidence_document = _evidence_document(request, authority)
    evidence_bytes = _canonical_json(evidence_document)
    payload = RunnerArtifactPayload(output, evidence_bytes)
    report = RunnerTestSupport.report_document(request, 0, (payload,))
    report["capabilities"] = _capability_result(request, payload.reference, authority)
    report["provenance"] = Dict{String,Any}(
        "snapshots" => Any[],
        "train_steps" => Any[],
        "selftest" => nothing,
        "update_evidence" => nothing,
        "source_state_configuration_sha256" => nothing,
    )
    result = RunnerExecutionResult(0, _canonical_json(report), (payload,))
    return (
        request = request,
        authority = authority,
        evidence_document = evidence_document,
        payload = payload,
        report = report,
        result = result,
    )
end

function result_with_report_mutation(
    fixture,
    mutation;
    exit_code = fixture.result.exit_code,
)
    report = deepcopy(fixture.report)
    mutation(report)
    outputs = exit_code == 0 ? fixture.result.outputs : ()
    return RunnerExecutionResult(exit_code, _canonical_json(report), outputs)
end

end


using .RunnerCapabilityTestSupport
