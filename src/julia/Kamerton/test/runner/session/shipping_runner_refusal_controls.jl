# Shipping runner refusal controls, Reactant session-prepare contract, and live CLI launcher audit.

isdefined(@__MODULE__, :_shipping_wire_request) || include("shipping_runner_verbs_tests.jl")

function _assert_shipping_cached_backward_parity(
    bwd_out,
    cbwd_out,
    cbwd_out2;
    is_reactant::Bool,
)
    @test cbwd_out["backward_output"].bytes == bwd_out["backward_output"].bytes
    @test cbwd_out["gradient_snapshot"].bytes == cbwd_out2["gradient_snapshot"].bytes
    if !is_reactant
        @test cbwd_out["gradient_snapshot"].bytes == bwd_out["gradient_snapshot"].bytes
        return nothing
    end
    bwd_recs = _shipping_read_pack(bwd_out["gradient_snapshot"].bytes)
    cbwd_recs = _shipping_read_pack(cbwd_out["gradient_snapshot"].bytes)
    @test Tuple((r.name, r.dtype, r.shape) for r in cbwd_recs) ==
          Tuple((r.name, r.dtype, r.shape) for r in bwd_recs)
    for (br, cr) in zip(bwd_recs, cbwd_recs)
        if endswith(br.name, ".weight")
            @test cr.payload_storage == br.payload_storage
        else
            vals = Kamerton._float32_values(cr.payload_storage)
            @test all(isfinite, vals) && any(!iszero, vals)
        end
    end
    return nothing
end

function _shipping_override_execution(
    execution::ExecutionConfiguration;
    provider_id = execution.provider_id,
    compute_dtype = execution.compute_dtype,
    storage_dtype = execution.storage_dtype,
)
    return ExecutionConfiguration(;
        engine_id = execution.engine_id,
        backend_id = execution.backend_id,
        provider_id,
        configuration_id = execution.configuration_id,
        target_id = execution.target_id,
        device_id = execution.device_id,
        master_dtype = execution.master_dtype,
        compute_dtype,
        accumulation_dtype = execution.accumulation_dtype,
        storage_dtype,
        materialization_permission = execution.materialization_permission,
    )
end

function assert_shipping_runner_refusals(executor, execution)
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    cap_out = _shipping_output_decls((("capability_evidence", protocol_json),))
    fixture = _native_cyclic_training_fixture(execution)
    param_row = _native_train_base_rows(fixture)[1]
    inspect_req, inspect_payloads = _shipping_wire_request(
        "inspect",
        execution,
        Kamerton._parse_json(serialize_configuration(fixture.configuration)),
        (param_row,),
        _shipping_output_decls((("diagnostic_snapshot", protocol_json),)),
    )
    inspect_res = _shipping_exec(executor, inspect_req, inspect_payloads)
    inspect_err = Dict(_shipping_report_dict(inspect_res)["error"].members)
    @test inspect_res.exit_code == 1
    @test inspect_err["reason_code"] == "operation_not_implemented"
    @test occursin("inspect", lowercase(inspect_err["message"]))
    fp16_exec = _shipping_override_execution(
        execution;
        compute_dtype = :fp16,
        storage_dtype = :fp16,
    )
    fp16_req, _ =
        _shipping_wire_request("capabilities", fp16_exec, Dict{String,Any}(), (), cap_out)
    fp16_res = _shipping_capabilities_exec(executor, fp16_req)
    fp16_err = Dict(_shipping_report_dict(fp16_res)["error"].members)
    @test fp16_res.exit_code == 2
    @test fp16_err["reason_code"] == "fp16_not_in_training_recipe"
    @test occursin("fp16", lowercase(fp16_err["message"]))
    undeclared =
        _shipping_override_execution(execution; provider_id = "undeclared_provider")
    und_req, _ =
        _shipping_wire_request("capabilities", undeclared, Dict{String,Any}(), (), cap_out)
    und_res = _shipping_capabilities_exec(executor, und_req)
    und_err = Dict(_shipping_report_dict(und_res)["error"].members)
    @test und_res.exit_code == 1
    @test und_err["reason_code"] == "operation_not_implemented"
    @test !isempty(und_err["message"])
    return nothing
end

function assert_reactant_cpu_session_prepare_contract(extension, execution)
    fixture = _native_cyclic_training_fixture(execution)
    cfg = fixture.configuration
    freeze = OptimizerFreezeSelection(cfg.model_configuration, (UInt64(0),))
    sources = (;
        admitted = (;
            fixture.parameters,
            fixture.state,
            fixture.initialization,
            history = nothing,
            freeze,
        ),
        session_preparation = true,
        owned_training = (; products = identity),
        owned_runtime = (; failure = Kamerton._runner_native_error),
    )
    expected = native_session_candidate_bytes(
        cfg,
        (; parameter_registry = fixture.parameters, state_and_ledger = fixture.state),
    )
    owner = extension._reactant_runner_native_products("train", cfg, sources)
    @test owner isa Kamerton.ComputeTrainOwner
    @test !owner.retired
    compiled_after_prepare = extension._reactant_compiled_step_cache_size()
    prepared_params = owner.params
    actual = Kamerton._runner_resident_candidate(
        owner,
        cp -> Kamerton._runner_checkpoint_candidate(cfg, cp),
    )
    @test native_session_candidate_bytes(cfg, actual) == expected
    @test owner.optimizer_state.update_count == 0 && owner.step_cursor == 0
    @test owner.transfer_counts.full_payload_uploads == UInt64(1)
    @test owner.transfer_counts.loss_scalar_reads == UInt64(0)
    slot = Kamerton.compute_place_training_batch(owner, fixture.inputs[1], fixture.target)
    for ordinal = 1:2
        Kamerton.compute_train_step!(owner, slot, freeze)
        @test owner.optimizer_state.update_count == UInt64(ordinal)
        @test owner.params === prepared_params
        @test extension._reactant_compiled_step_cache_size() == compiled_after_prepare
        @test Array(owner.optimizer_state.first_beta_products)[1] == 1.0f0
        @test Array(owner.optimizer_state.second_beta_products)[1] == 1.0f0
    end
    return nothing
end

function assert_unified_reactant_route_selection(select_backend)
    rows = Kamerton._runner_declared_execution_routes("julia")
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    outputs = _shipping_output_decls((("capability_evidence", protocol_json),))
    for device in ("cpu", "gfx1151")
        route = only(
            row for row in rows if
            row["device_id"] == device && row["backend_id"] == "reactant_xla"
        )
        execution = Kamerton._execution_from_json(
            Kamerton._parse_json(Kamerton._canonical_json(route)),
        )
        request, _ = _shipping_wire_request("capabilities", execution, Dict(), (), outputs)
        @test select_backend(request) == (device == "cpu" ? "cpu" : "rocm")
    end
end

function assert_unified_cpu_launcher_live()
    root = Kamerton._runner_repository_root()
    reactant_env = joinpath(root, "src", "julia", "Kamerton", "environments", "reactant")
    launcher = joinpath(root, "src", "julia", "Kamerton", "bin", "julia.jl")
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    route = only(
        row["resolved_execution"] for
        row in Kamerton._runner_training_state_residency("julia") if
        row["resolved_execution"]["backend_id"] == "cpu_blas" &&
            row["resolved_execution"]["configuration_id"] == "capability_query" &&
            row["resolved_execution"]["compute_dtype"] == "bf16"
    )
    execution =
        Kamerton._execution_from_json(Kamerton._parse_json(Kamerton._canonical_json(route)))
    cap_req, _ = _shipping_wire_request(
        "capabilities",
        execution,
        Dict{String,Any}(),
        (),
        _shipping_output_decls((("capability_evidence", protocol_json),)),
    )
    mktempdir() do dir
        req_path = joinpath(dir, "request.json")
        rep_path = joinpath(dir, "out", "report.json")
        write(req_path, Vector{UInt8}(codeunits(cap_req.canonical_json)))
        audit_script =
            "include(" *
            repr(launcher) *
            "); code = julia_ordinary_main(" *
            repr(["capabilities", "--request", req_path, "--report", rep_path]) *
            "); println(\"CPU_LAUNCH enzyme=\", Base.get_extension(Kamerton, :KamertonEnzymeExt) !== nothing, \" isolated=\", !any(k -> k.name == \"Reactant\", keys(Base.loaded_modules))); exit(code)"
        cmd = `$(Base.julia_cmd()) --startup-file=no --history-file=no --depwarn=error --project=$reactant_env -e $audit_script`
        cmd = addenv(
            cmd,
            "JULIA_LOAD_PATH" => "@:@stdlib",
            "OPENBLAS_NUM_THREADS" => "1",
            _SHIPPING_SOURCE_ENV...,
        )
        out_buf = IOBuffer()
        err_buf = IOBuffer()
        proc = run(
            pipeline(ignorestatus(cmd); stdout = out_buf, stderr = err_buf);
            wait = false,
        )
        finished = timedwait(() -> !process_running(proc), 120.0)
        if finished !== :ok
            kill(proc, Base.SIGKILL)
        end
        wait(proc)
        text = String(take!(out_buf))
        err_text = String(take!(err_buf))
        proc.exitcode == 0 || @error "CPU launcher failed" finished text err_text
        @test finished === :ok
        @test proc.exitcode == 0
        @test occursin("CPU_LAUNCH enzyme=true isolated=true", text)
        @test isfile(rep_path)
        if proc.exitcode == 0
            report = Dict(Kamerton._parse_json(read(rep_path)).members)
            predicates = Dict(report["capabilities"].members)["predicate_rows"]
            references = [Dict(row.members)["evidence_reference"] for row in predicates]
            commands = [
                Dict(reference.members)["producer_argv"] for
                reference in references if reference !== nothing
            ]
            @test !isempty(commands)
            @test all(
                ==([
                    "kamerton-engine-julia",
                    "capabilities",
                    "--request",
                    "request.json",
                    "--report",
                    "out/report.json",
                ]),
                commands,
            )
        end
    end
    return nothing
end

include("../diagnostics/reactant_capture_controls.jl")
