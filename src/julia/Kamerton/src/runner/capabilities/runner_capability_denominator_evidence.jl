function _runner_provider_registrations(authority::RunnerCapabilityAuthority)
    return Tuple(
        registration for
        registration in authority.registrations if registration.dtype === nothing &&
            registration.predicate_kind != _RUNNER_ENVIRONMENT_MATH_KIND
    )
end

function _runner_target_only_provider_predicates(registrations)
    return Any[
        Dict{String,Any}(
            "predicate_id" => row.predicate_id,
            "predicate_value" => row.predicate_kind == _RUNNER_TARGET_IDENTITY_KIND,
        ) for row in registrations if
        row.dtype === nothing && row.predicate_kind != _RUNNER_ENVIRONMENT_MATH_KIND
    ]
end

function _runner_validate_evidence_denominators(
    root::Dict,
    authority::RunnerCapabilityAuthority,
)
    dtype_rows = _runner_array(root["dtype_predicates"], "capability dtype_predicates")
    length(dtype_rows) == length(_RUNNER_CAPABILITY_DTYPES) || throw(
        RunnerError(:invalid_result, "capability evidence dtype denominator is incomplete"),
    )
    for (index, dtype) in enumerate(_RUNNER_CAPABILITY_DTYPES)
        row = _runner_closed_object(
            dtype_rows[index],
            (
                "dtype",
                "type_present",
                "library_accelerated",
                "native_matrix_core_on_this_device",
            ),
            "capability evidence dtype row",
        )
        _runner_string(row["dtype"], "evidence dtype") == dtype || throw(
            RunnerError(:invalid_result, "capability evidence dtype order is noncanonical"),
        )
        for kind in _RUNNER_DTYPE_PREDICATE_KINDS
            _runner_capability_answer(row[kind], "evidence dtype predicate")
        end
    end
    provider_rows = _runner_array(root["provider_predicates"], "provider_predicates")
    registrations = _runner_provider_registrations(authority)
    length(provider_rows) == length(registrations) || throw(
        RunnerError(
            :invalid_result,
            "capability provider predicate denominator is incomplete",
        ),
    )
    for index in eachindex(registrations)
        row = _runner_closed_object(
            provider_rows[index],
            ("predicate_id", "predicate_value"),
            "capability provider predicate",
        )
        _runner_string(row["predicate_id"], "provider predicate_id") ==
        registrations[index].predicate_id || throw(
            RunnerError(
                :invalid_result,
                "capability provider predicate order or identity is invalid",
            ),
        )
        _runner_capability_boolean(row["predicate_value"], "provider predicate_value")
    end
    return nothing
end

function _runner_validate_dtype_probe_word(
    probe::Dict,
    field::String;
    role::String = "probe",
)
    text = _runner_string(probe[field], "$role $field")
    ncodeunits(text) == 16 && occursin(r"\A[0-9a-f]{16}\z", text) || throw(
        RunnerError(:invalid_result, "$role $field is not canonical 64-bit lowercase hex"),
    )
    return text
end

function _runner_validate_dtype_probe_row(
    probe_object,
    predicate_object,
    dtype::String,
    expected_word,
    require_unclaimed_acceleration::Bool,
)
    probe = _runner_closed_object(
        probe_object,
        ("dtype", "expected_bits", "observed_bits", "passed"),
        "dtype probe",
    )
    _runner_string(probe["dtype"], "probe dtype") == dtype ||
        throw(RunnerError(:invalid_result, "dtype probe order is noncanonical"))
    expected_bits = _runner_validate_dtype_probe_word(probe, "expected_bits")
    observed_bits = _runner_validate_dtype_probe_word(probe, "observed_bits")
    expected_word === nothing ||
        expected_bits == _runner_capability_word(expected_word) ||
        throw(
            RunnerError(
                :invalid_result,
                "dtype probe differs from the executed conversion case",
            ),
        )
    passed = _runner_capability_boolean(probe["passed"], "probe passed")
    passed == (expected_bits == observed_bits) || throw(
        RunnerError(:invalid_result, "dtype probe verdict differs from its observed bits"),
    )
    row = Dict((predicate_object::_JsonObject).members)
    row["type_present"] === passed || throw(
        RunnerError(:invalid_result, "dtype presence differs from its executed probe"),
    )
    require_unclaimed_acceleration || return nothing
    row["library_accelerated"] == "not_claimed" &&
    row["native_matrix_core_on_this_device"] == "not_claimed" || throw(
        RunnerError(
            :invalid_result,
            "host conversion evidence cannot claim library or matrix-core execution",
        ),
    )
    return nothing
end

function _runner_validate_dtype_probe_rows(
    root::Dict;
    expected_words = nothing,
    require_unclaimed_acceleration::Bool = true,
)
    probes = _runner_array(root["dtype_probes"], "capability dtype_probes")
    predicates = _runner_array(root["dtype_predicates"], "capability dtype_predicates")
    length(probes) == length(_RUNNER_CAPABILITY_DTYPES) ||
        throw(RunnerError(:invalid_result, "dtype probe denominator is incomplete"))
    for (index, dtype) in enumerate(_RUNNER_CAPABILITY_DTYPES)
        expected_word = expected_words === nothing ? nothing : expected_words[index]
        _runner_validate_dtype_probe_row(
            probes[index],
            predicates[index],
            dtype,
            expected_word,
            require_unclaimed_acceleration,
        )
    end
    return nothing
end

"""
Every dtype-presence predicate equals its executed conversion probe. This host evidence schema
does not supply a library or matrix-core execution probe; those capabilities remain unclaimed,
including on the separately declared BLAS route.
"""
_runner_validate_dtype_probes(root::Dict) =
    _runner_validate_dtype_probe_rows(root; require_unclaimed_acceleration = true)
