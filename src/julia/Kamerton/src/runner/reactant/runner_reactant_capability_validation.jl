function _runner_require_reactant_matmul_execution(executed, dtype, modules)
    all(value -> value isa String && !isempty(strip(value)), modules) ||
        throw(RunnerError(:invalid_result, "Reactant compile artifact is empty or invalid"))
    dtype in _RUNNER_CAPABILITY_DTYPES && executed && !isempty(modules) || throw(
        RunnerError(
            :invalid_result,
            "Reactant compile artifact does not match its supported executed route",
        ),
    )
    return nothing
end

"""Expected fixture metadata only; observed numerical results never come from the host battery."""
function _runner_reactant_witness_expectations()
    fixture = _AUTHENTICATED_STRICT_MATH_FIXTURE[]
    fixture === nothing &&
        throw(StrictMathFixtureError("strict fixture is not authenticated"))
    rows = [(id = "environment", word = UInt64(1), expected_class = :environment)]
    for (prefix, cases) in (
        ("log32", fixture.logarithm_rows),
        ("div32", fixture.division_rows),
        ("sqrt32", fixture.square_root_rows),
    )
        for (index, row) in enumerate(cases)
            refused = _strict_fixture_row_refused(prefix, row)
            push!(
                rows,
                (
                    id = "$prefix.$(index - 1)",
                    word = refused ? _STRICT_WITNESS_REFUSAL :
                           _strict_expected_word(row.expected_bits, row.expected_class),
                    expected_class = refused ? :refused : row.expected_class,
                ),
            )
        end
    end
    return Tuple(rows)
end

function _runner_validate_reactant_witnesses(root::Dict)
    fixture = Dict((root["fixture_identity"]::_JsonObject).members)
    fixture == _runner_strict_fixture_document() || throw(
        RunnerError(
            :invalid_result,
            "Reactant strict fixture identity is stale or foreign",
        ),
    )
    expected = _runner_reactant_witness_expectations()
    rows = root["witness_results"]
    length(rows) == length(expected) ||
        throw(RunnerError(:invalid_result, "Reactant strict witness roster is incomplete"))
    for (value, template) in zip(rows, expected)
        row = Dict((value::_JsonObject).members)
        row["witness_id"] == template.id &&
        row["expected_bits"] == _runner_capability_word(template.word) || throw(
            RunnerError(
                :invalid_result,
                "Reactant strict witness expectation differs from its fixture",
            ),
        )
        observed = parse(UInt64, row["observed_bits"]; base = 16)
        passed = if template.expected_class in (:environment, :refused)
            observed == template.word
        elseif observed > typemax(UInt32)
            false
        else
            _matches_fixture_result(
                reinterpret(Float32, UInt32(observed)),
                template.expected_class === :finite ? UInt32(template.word) : nothing,
                template.expected_class,
            )
        end
        row["passed"] === passed || throw(
            RunnerError(
                :invalid_result,
                "Reactant witness verdict contradicts its observed bits",
            ),
        )
    end
    return nothing
end

function _runner_require_reactant_cpu_target_join(value, target)
    row = _runner_closed_object(
        value,
        ("pjrt_local_hardware_id", "target_value", "runtime_path", "runtime_sha256"),
        "Reactant CPU target join",
    )
    ordinal =
        _runner_byte_count(row["pjrt_local_hardware_id"], "PJRT CPU local hardware id")
    ordinal <= typemax(Cint) &&
    target.scheme == _RUNNER_HOST_TARGET_SCHEME &&
    row["target_value"] == target.value == _runner_host_target_value() &&
    _reactant_valid_runtime_library_path(row["runtime_path"]) || throw(
        RunnerError(
            :invalid_result,
            "Reactant CPU target evidence substitutes its allocation",
        ),
    )
    _runner_sha256(row["runtime_sha256"], "Reactant CPU runtime identity")
    return nothing
end

function _runner_reactant_cpu_target_record(observation, runtime_sha256::String)
    observation.scheme == _RUNNER_HOST_TARGET_SCHEME &&
    _reactant_valid_runtime_library_path(observation.runtime_path) || throw(
        RunnerError(
            :invalid_result,
            "Reactant CPU evidence requires its host target scheme and runtime path",
        ),
    )
    _runner_sha256(runtime_sha256, "Reactant CPU runtime identity")
    return Dict{String,Any}(
        "pjrt_local_hardware_id" => string(observation.pjrt_local_hardware_id),
        "target_value" => observation.value,
        "runtime_path" => observation.runtime_path,
        "runtime_sha256" => runtime_sha256,
    )
end

function _runner_require_reactant_target_join(value, target; environment = ENV)
    target.scheme == _RUNNER_HOST_TARGET_SCHEME &&
        return _runner_require_reactant_cpu_target_join(value, target)
    row = _runner_closed_object(
        value,
        (
            "pjrt_local_hardware_id",
            "hip_device_ordinal",
            "target_value",
            "runtime_version",
            "runtime_path",
            "runtime_sha256",
            "shim_path",
            "shim_sha256",
        ),
        "Reactant target join",
    )
    local_id = _runner_byte_count(row["pjrt_local_hardware_id"], "PJRT local hardware id")
    local_id <= typemax(Cint) &&
    local_id ==
    _runner_byte_count(row["hip_device_ordinal"], "queried HIP device ordinal") &&
    row["target_value"] == target.value &&
    target.scheme == _RUNNER_DEVICE_TARGET_SCHEME || throw(
        RunnerError(
            :invalid_result,
            "Reactant target evidence substitutes its executed device",
        ),
    )
    _runner_capability_positive_u64(row["runtime_version"], "HIP runtime version")
    deployment = try
        _reactant_rocm_deployment(environment)
    catch error
        error isa CapabilityRefused || rethrow()
        throw(
            RunnerError(
                :invalid_result,
                "Reactant target evidence names an unavailable runtime",
            ),
        )
    end
    runtime_path = row["runtime_path"]
    _reactant_runtime_path_matches(runtime_path, deployment.hip_runtime) &&
    row["shim_path"] == "build/reactant-hip-target/libkamerton_reactant_hip_target.so" ||
        throw(
            RunnerError(
                :invalid_result,
                "Reactant target evidence names another runtime or shim",
            ),
        )
    _runner_sha256(row["runtime_sha256"], "HIP runtime identity")
    _runner_sha256(row["shim_sha256"], "loaded target shim identity")
    return nothing
end

function _runner_parse_capability_evidence_route(
    ::Val{:reactant_xla},
    document::_JsonObject,
    authority::RunnerCapabilityAuthority,
)
    return _runner_parse_reactant_capability_evidence(document, authority)
end

function _runner_parse_reactant_capability_evidence(
    document::_JsonObject,
    authority::RunnerCapabilityAuthority,
)
    root = _runner_closed_object(
        document,
        _RUNNER_REACTANT_EVIDENCE_FIELDS,
        "Reactant capability evidence",
    )
    root["assessment_identity"] == _runner_device_assessment_identity(document) || throw(
        RunnerError(
            :invalid_result,
            "Reactant assessment does not bind all executed facts",
        ),
    )
    root["battery_revision"] == _RUNNER_CAPABILITY_BATTERY_REVISION ||
        throw(RunnerError(:invalid_result, "Reactant battery revision is unknown"))
    _runner_validate_resident_forward_rows(
        root["resident_forward_sequence"],
        authority.requested_execution.engine_id,
    )
    _runner_capability_nonblank(
        root["executed_runtime_identity"],
        "Reactant executing runtime",
    )
    root["producer_identity_sha256"] == authority.producer_identity_sha256 ||
        throw(RunnerError(:invalid_result, "Reactant evidence names another producer"))
    key = _runner_capability_device_key(root["device_key"], "Reactant executed device key")
    _runner_require_reactant_target_join(root["target_join"], key.target_identity)
    _runner_validate_fixture_identity(root["fixture_identity"])
    strict =
        _runner_capability_boolean(root["predicate_value"], "Reactant strict predicate")
    root["predicate_id"] ==
    _runner_require_registration(authority, nothing, _RUNNER_ENVIRONMENT_MATH_KIND).predicate_id ||
        throw(
            RunnerError(
                :invalid_result,
                "Reactant strict predicate belongs to another route",
            ),
        )
    _runner_validate_witness_results(root["witness_results"], strict)
    _runner_validate_reactant_witnesses(root)
    _runner_validate_evidence_denominators(root, authority)
    target_registration =
        _runner_require_registration(authority, nothing, _RUNNER_TARGET_IDENTITY_KIND)
    for value in root["provider_predicates"]
        row = Dict((value::_JsonObject).members)
        row["predicate_value"] ===
        (row["predicate_id"] == target_registration.predicate_id) || throw(
            RunnerError(
                :invalid_result,
                "Reactant claims only its observed target, not vendor instruction routes",
            ),
        )
    end
    _runner_validate_reactant_dtype_probes(root)
    _runner_validate_reactant_matmul_probes(root)
    return (;
        document,
        root,
        device_key = key,
        topology = _runner_device_topology_expectations(root["topology_queries"]),
    )
end

"""Only a retained executed vendor custom-call establishes library acceleration, not ISA."""
function _runner_reactant_vendor_targets(modules)
    return sort!(
        unique(
            String[
                matched.captures[1] for text in modules for matched in
                eachmatch(r"custom_call_target=\"(__cublas\$(?:lt\$matmul|gemm))\"", text)
            ],
        ),
    )
end

function _runner_validate_reactant_matmul_probes(root::Dict)
    rows = _runner_array(root["matmul_probes"], "Reactant matmul probes")
    length(rows) == length(_RUNNER_CAPABILITY_DTYPES) || throw(
        RunnerError(:invalid_result, "Reactant matmul probe denominator is incomplete"),
    )
    for (index, dtype) in enumerate(_RUNNER_CAPABILITY_DTYPES)
        row = _runner_closed_object(
            rows[index],
            (
                "dtype",
                "executed",
                "hlo_modules",
                "vendor_custom_call_targets",
                "library_accelerated",
            ),
            "Reactant matmul probe",
        )
        row["dtype"] == dtype ||
            throw(RunnerError(:invalid_result, "Reactant matmul dtype order differs"))
        executed = _runner_capability_boolean(row["executed"], "Reactant matmul execution")
        modules = _runner_array(row["hlo_modules"], "executed XLA modules")
        _runner_require_reactant_matmul_execution(executed, dtype, modules)
        targets = _runner_reactant_vendor_targets(modules)
        row["vendor_custom_call_targets"] == targets || throw(
            RunnerError(
                :invalid_result,
                "Reactant vendor targets contradict its retained HLO",
            ),
        )
        predicates = Dict((root["dtype_predicates"][index]::_JsonObject).members)
        expected = isempty(targets) ? "not_claimed" : true
        row["library_accelerated"] == expected &&
        predicates["library_accelerated"] == expected &&
        predicates["native_matrix_core_on_this_device"] == "not_claimed" || throw(
            RunnerError(
                :invalid_result,
                "Reactant acceleration predicates exceed retained compile evidence",
            ),
        )
    end
    return nothing
end

_runner_validate_reactant_dtype_probes(root::Dict) = _runner_validate_dtype_probe_rows(
    root;
    expected_words = _RUNNER_DTYPE_PROBE_EXPECTED,
    require_unclaimed_acceleration = false,
)
