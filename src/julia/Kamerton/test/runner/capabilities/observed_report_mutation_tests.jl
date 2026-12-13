function _shipping_capabilities_exec(executor, request)
    return mktempdir() do dir
        req_path = joinpath(dir, "request.json")
        rep_path = joinpath(dir, "out", "report.json")
        ev_path = joinpath(dir, "out", "capability_evidence.json")
        write(req_path, Vector{UInt8}(codeunits(request.canonical_json)))
        exit_code = withenv(_SHIPPING_SOURCE_ENV...) do
            Kamerton._runner_ordinary_main(
                ["capabilities", "--request", req_path, "--report", rep_path];
                executor,
            )
        end
        report_bytes = isfile(rep_path) ? read(rep_path, String) : ""
        evidence_bytes = isfile(ev_path) ? read(ev_path, String) : nothing
        return (; exit_code, report_bytes, evidence_bytes)
    end
end

function _assert_shipping_capabilities(executor, execution; is_reactant::Bool)
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    cap_req, _ = _shipping_wire_request(
        "capabilities",
        execution,
        Dict{String,Any}(),
        (),
        _shipping_output_decls((("capability_evidence", protocol_json),)),
    )
    cap_res = _shipping_capabilities_exec(executor, cap_req)
    @test cap_res.exit_code == 0
    @test cap_res.evidence_bytes !== nothing
    cap_ev =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(cap_res.evidence_bytes))).members)
    @test any(cap_ev["resident_forward_sequence"]) do row_obj
        row = Dict(row_obj.members)
        exec_doc = Dict(row["resolved_execution"].members)
        exec_doc["provider_id"] == execution.provider_id && row["status"] == "implemented"
    end
    if !is_reactant
        runtime_id = cap_ev["executed_runtime_identity"]
        @test occursin(
            r"mechanism=(pinned_sgemm|pinned_sbgemm_ftz_daz_permitted|pinned_sgemm_widened_bf16) threads=[1-9][0-9]*",
            runtime_id,
        )
        @test occursin("julia_threads=", runtime_id)
        @test occursin("blas_threads_basis=", runtime_id)
    else
        @test length(cap_ev["matmul_probes"]) == 2
        @test length(cap_ev["dtype_probes"]) == 2
        @test !isempty(cap_ev["witness_results"])
        if execution.device_id != "cpu"
            assert_observed_gpu_report_binding(cap_req, cap_res, cap_ev)
        end
    end
    return nothing
end

_shipping_cfg(
    base::ConfigurationRecord;
    workload = base.workload_configuration,
    optimizer = base.optimizer_configuration,
) = ConfigurationRecord(;
    contract_id = CONFIGURATION_CONTRACT_ID,
    model_configuration = base.model_configuration,
    workload_configuration = workload,
    optimizer_configuration = optimizer,
    execution_configuration = base.execution_configuration,
)

"""Challenge the retained physical report; do not start another capability probe."""
function assert_observed_gpu_report_binding(request, result, evidence)
    report = Dict{String,Any}(Kamerton._parse_json(codeunits(result.report_bytes)).members)
    capabilities = Dict(report["capabilities"].members)
    references =
        (Dict(row.members)["evidence_reference"] for row in capabilities["predicate_rows"])
    proof =
        Dict(first(reference for reference in references if !isnothing(reference)).members)
    execution = request.requested_execution
    authority = RunnerCapabilityAuthority(
        execution;
        target_identity_scheme = Kamerton._runner_capability_route_scheme(execution),
        target_identity_value = execution.device_id,
        producer_identity_sha256 = proof["producer_identity_sha256"],
        producer_argv = Tuple(proof["producer_argv"]),
    )
    payload = RunnerArtifactPayload(
        only(request.expected_outputs),
        codeunits(result.evidence_bytes),
    )
    authenticate(document) = Kamerton._authenticate_runner_result(
        request,
        RunnerExecutionResult(0, Kamerton._canonical_json(document), (payload,)),
        authority,
    )
    @test authenticate(report) === nothing

    # Adding a field to public provenance or substituting a published predicate invalidates the result.
    extra = Dict{String,Any}(report["provenance"].members)
    extra["producer_identity_sha256"] = proof["producer_identity_sha256"]
    altered = Kamerton._runner_capability_result(payload, authority)
    dtype = only(
        row for row in altered["predicate_rows"] if
        endswith(row["predicate_id"], ".bf16.type_present")
    )
    dtype["predicate_value"] = !dtype["predicate_value"]
    for modified in (
        merge(report, Dict("provenance" => extra)),
        merge(report, Dict("capabilities" => altered)),
    )
        error = captured_test_failure(() -> authenticate(modified))
        @test error isa RunnerError && error.code === :invalid_result
    end

    assert_forged_capability_evidence_refused(request, authority, evidence)
end

function assert_forged_capability_evidence_refused(request, authority, evidence)
    # Rehash the forged device to distinguish device authentication from a stale-digest refusal.
    wrong_join = Dict{String,Any}(evidence["target_join"].members)
    wrong_join["target_value"] = request.requested_execution.device_id * "-other"
    for (field, value, rehash) in (
        ("assessment_identity", repeat("0", 64), false),
        ("target_join", wrong_join, true),
        ("schema", "unsupported.capability.schema", true),
    )
        changed = merge(evidence, Dict(field => value))
        if rehash
            delete!(changed, "assessment_identity")
            changed["assessment_identity"] =
                bytes2hex(Kamerton.sha256(Kamerton._canonical_json(changed)))
        end
        error = captured_test_failure(
            () -> Kamerton._runner_capability_success(request, authority, changed),
        )
        @test error isa RunnerError && error.code === :invalid_result
    end
end
