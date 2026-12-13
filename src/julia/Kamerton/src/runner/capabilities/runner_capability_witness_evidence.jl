function _runner_strict_fixture_document()
    fixture = strict_math_fixture_identity()
    return Dict{String,Any}(
        "byte_count" => string(fixture.byte_count),
        "schema_version" => fixture.schema_version,
        "sha256" => fixture.sha256,
        "source_path" => fixture.source_path,
    )
end

function _runner_strict_witness_rows(witnesses)
    return Any[
        Dict{String,Any}(
            "witness_id" => witness.witness_id,
            "expected_bits" => _runner_capability_word(witness.expected_word),
            "observed_bits" => _runner_capability_word(witness.observed_word),
            "passed" => witness.passed,
        ) for witness in witnesses
    ]
end

function _runner_validate_fixture_identity(value)
    fixture = _runner_closed_object(
        value,
        ("byte_count", "schema_version", "sha256", "source_path"),
        "capability fixture identity",
    )
    _runner_capability_positive_u64(fixture["byte_count"], "fixture byte_count")
    _runner_capability_nonblank(fixture["schema_version"], "fixture schema_version")
    _runner_sha256(fixture["sha256"], "fixture sha256")
    _runner_artifact_path(fixture["source_path"], "fixture source_path")
    return nothing
end

function _runner_validate_witness_results(value, predicate_value::Bool)
    witnesses = _runner_array(value, "capability witness_results")
    !isempty(witnesses) ||
        throw(RunnerError(:invalid_result, "capability witness_results must be nonempty"))
    identifiers = String[]
    passed = Bool[]
    for witness in witnesses
        row = _runner_closed_object(
            witness,
            ("expected_bits", "observed_bits", "passed", "witness_id"),
            "capability witness",
        )
        for field in ("expected_bits", "observed_bits")
            _runner_validate_dtype_probe_word(row, field; role = "witness")
        end
        push!(passed, _runner_capability_boolean(row["passed"], "witness passed"))
        push!(identifiers, _runner_capability_nonblank(row["witness_id"], "witness_id"))
    end
    length(Set(identifiers)) == length(identifiers) ||
        throw(RunnerError(:invalid_result, "capability witness identities are duplicated"))
    all(passed) == predicate_value || throw(
        RunnerError(
            :invalid_result,
            "strict capability predicate differs from its witness results",
        ),
    )
    return nothing
end
