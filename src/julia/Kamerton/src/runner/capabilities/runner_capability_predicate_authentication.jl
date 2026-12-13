function _runner_capability_flat_key(record::Dict, role::String)
    return (
        engine_id = _runner_capability_nonblank(record["engine_id"], "$role engine_id"),
        backend_id = _runner_capability_nonblank(record["backend_id"], "$role backend_id"),
        provider_id = _runner_capability_nonblank(
            record["provider_id"],
            "$role provider_id",
        ),
        device_id = _runner_capability_nonblank(record["device_id"], "$role device_id"),
        target_identity = _runner_capability_target(
            record["target_identity"],
            "$role target",
        ),
    )
end

function _runner_expected_predicate_pointer(
    registration::_RunnerCapabilityRegistration,
    authority::RunnerCapabilityAuthority,
)
    registration.predicate_kind == _RUNNER_ENVIRONMENT_MATH_KIND &&
        return "/predicate_value"
    if registration.dtype !== nothing
        dtype_index = findfirst(==(registration.dtype), _RUNNER_CAPABILITY_DTYPES)
        dtype_index isa Int || throw(
            RunnerError(
                :invalid_result,
                "predicate dtype is outside the evidence denominator",
            ),
        )
        if authority.requested_execution.backend_id == "reactant_xla" &&
           registration.predicate_kind == "library_accelerated"
            return "/matmul_probes/$((dtype_index::Int) - 1)/library_accelerated"
        end
        return "/dtype_predicates/$((dtype_index::Int) - 1)/$(registration.predicate_kind)"
    end
    providers = _runner_provider_registrations(authority)
    provider_index = findfirst(
        candidate -> candidate.predicate_id == registration.predicate_id,
        providers,
    )
    provider_index === nothing && throw(
        RunnerError(
            :invalid_result,
            "provider predicate is outside the evidence denominator",
        ),
    )
    return "/provider_predicates/$(provider_index - 1)/predicate_value"
end

# source-exception: rules=SOURCE_FUNCTION_SIZE,SOURCE_COMPLEXITY; reason=Authenticate capability predicate denominator, evidence pointers, and assessment bindings in one row pass instead of 6-argument continuations; owner=Julia Family
function _runner_validate_capability_predicates(
    values,
    evidence,
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
    device_key,
)
    rows = _runner_array(values, "capability predicate_rows")
    length(rows) == length(authority.registrations) || throw(
        RunnerError(:invalid_result, "capability predicate denominator is incomplete"),
    )
    predicates = Dict{String,Any}()
    for index in eachindex(rows)
        raw = rows[index] isa _JsonObject ? Dict(rows[index].members) : Dict{String,Any}()
        unclaimed = get(raw, "predicate_value", nothing) == "not_claimed"
        fields = (
            "engine_id",
            "backend_id",
            "provider_id",
            "device_id",
            "target_identity",
            "predicate_id",
            "predicate_value",
            "evidence_reference",
        )
        row = _runner_closed_object(
            rows[index],
            unclaimed ? (fields..., "missing_proof") : fields,
            "capability predicate row",
        )
        _runner_capability_flat_key(row, "capability predicate") == device_key || throw(
            RunnerError(:invalid_result, "capability predicate belongs to another device"),
        )
        registration = authority.registrations[index]
        predicate_id = _runner_string(row["predicate_id"], "capability predicate_id")
        predicate_id == registration.predicate_id || throw(
            RunnerError(
                :invalid_result,
                "capability predicate order or identity is noncanonical",
            ),
        )
        raw_value = row["predicate_value"]
        predicate_value =
            registration.dtype === nothing ?
            _runner_capability_boolean(raw_value, "provider predicate_value") :
            _runner_capability_answer(raw_value, "dtype predicate_value")
        pointer = _runner_expected_predicate_pointer(registration, authority)
        _runner_resolve_json_pointer(evidence.document, pointer) == raw_value || throw(
            RunnerError(:invalid_result, "predicate evidence value disagrees with its row"),
        )
        reference = if raw_value == "not_claimed"
            row["evidence_reference"] === nothing &&
            _runner_capability_nonblank(row["missing_proof"], "missing proof") ==
            _runner_capability_missing_proof(registration, authority) || throw(
                RunnerError(
                    :invalid_result,
                    "not_claimed must name missing proof without claiming evidence",
                ),
            )
            nothing
        else
            authenticated = _runner_authenticate_capability_reference(
                row["evidence_reference"],
                artifact,
                authority,
                device_key,
            )
            authenticated.provenance_class == registration.evaluation_classification ||
                throw(
                    RunnerError(
                        :invalid_result,
                        "predicate evidence class differs from registration",
                    ),
                )
            authenticated.pointer == pointer || throw(
                RunnerError(
                    :invalid_result,
                    "predicate evidence pointer addresses another fact",
                ),
            )
            if authenticated.provenance_class == "compile_target"
                authenticated.capability_predicate ==
                (predicate_id = predicate_id, predicate_value = raw_value) || throw(
                    RunnerError(
                        :invalid_result,
                        "compile evidence predicate does not bind its exact row",
                    ),
                )
            elseif registration.predicate_kind == _RUNNER_ENVIRONMENT_MATH_KIND
                authenticated.query_id == evidence.root["assessment_identity"] || throw(
                    RunnerError(
                        :invalid_result,
                        "strict predicate query does not bind its assessment identity",
                    ),
                )
            else
                _runner_require_assessment_query(authenticated, evidence, authority)
            end
            authenticated
        end
        predicates[predicate_id] = (
            predicate_value = predicate_value,
            registration = registration,
            reference = reference,
        )
    end
    return predicates
end
