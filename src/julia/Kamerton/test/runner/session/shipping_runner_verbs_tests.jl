# End-to-end shipping runner tests across all 11 implemented ordinary verbs,
# framed --session (forward + cyclic train), refused verbs/dtypes, and launchers.

isdefined(@__MODULE__, :assert_native_cyclic_training_session) ||
    include("runner_native_session_test_support.jl")

const _SHIPPING_SOURCE_ENV = (
    "KAMERTON_SOURCE_COMMIT" => "0123456789abcdef0123456789abcdef01234567",
    "KAMERTON_SOURCE_TREE" => "89abcdef0123456789abcdef0123456789abcdef",
)

function _shipping_wire_request(verb::String, execution, configuration_doc, rows, outputs)
    references = RunnerArtifactReference[]
    payloads = RunnerArtifactPayload[]
    for (name, identity, path, bytes) in rows
        raw = bytes isa Vector{UInt8} ? bytes : Vector{UInt8}(codeunits(bytes))
        reference = RunnerArtifactReference(
            name,
            identity[1],
            identity[2],
            path,
            UInt64(length(raw)),
            bytes2hex(Kamerton.sha256(raw)),
        )
        push!(references, reference)
        push!(payloads, RunnerArtifactPayload(reference, raw))
    end
    document = RunnerTestSupport.request_document(
        verb = verb,
        request_id = "shipping-runner-" * verb,
        configuration = configuration_doc,
        inputs = Tuple(references),
        expected_outputs = Tuple(outputs),
    )
    document["requested_execution"] = RunnerTestSupport.execution_document(execution)
    return parse_request(Kamerton._canonical_json(document)), Tuple(payloads)
end

function _shipping_output_decls(pairs)
    return Tuple(
        RunnerOutputDeclaration(
            name,
            identity[1],
            identity[2],
            "out/$name." *
            (identity == Kamerton._RUNNER_TENSORPACK_IDENTITY ? "tensorpack" : "json"),
        ) for (name, identity) in pairs
    )
end

function _shipping_exec(executor, request, payloads)
    return withenv(_SHIPPING_SOURCE_ENV...) do
        Kamerton._execute_runner_request(executor, request, payloads)
    end
end

include("../forward/two_block_prediction_test_support.jl")
include("../training/frozen_source_identity_tests.jl")
include("../capabilities/observed_report_mutation_tests.jl")

_shipping_output_map(result) = Dict(out.reference.name => out for out in result.outputs)
_shipping_report_dict(result) =
    Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(result.report_bytes))).members)

function _shipping_read_pack(bytes)
    raw = Kamerton._runner_bytes(bytes)
    budget = TensorPackResourceBudget(;
        maximum_file_byte_count = length(raw),
        maximum_tensor_count = 64,
        maximum_total_payload_byte_count = length(raw),
    )
    return read_tensor_pack(
        raw;
        expected_sha256 = bytes2hex(Kamerton.sha256(raw)),
        resource_budget = budget,
    )
end

function _assert_shipping_init_and_forward_verbs(executor, fixture)
    execution = fixture.configuration.execution_configuration
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    init_cfg = _shipping_cfg(fixture.configuration; workload = nothing)
    init_input = Kamerton.initialization_input_bytes(UInt64(0x0123))
    init_req, init_payloads = _shipping_wire_request(
        "init",
        execution,
        Kamerton._parse_json(serialize_configuration(init_cfg)),
        (("initialization_input", protocol_json, "init_input.json", init_input),),
        _shipping_output_decls(Kamerton._RUNNER_INITIALIZATION_TRAINING_OUTPUTS),
    )
    init_res = _shipping_exec(executor, init_req, init_payloads)
    @test init_res.exit_code == 0 && length(init_res.outputs) == 5

    base_rows = _native_train_base_rows(fixture)
    param_row = base_rows[1]
    in_bytes =
        write_tensor_pack((Kamerton._engine_tensor_record("input", fixture.inputs[1]),))
    in2_bytes =
        write_tensor_pack((Kamerton._engine_tensor_record("input", fixture.inputs[2]),))
    tgt_bytes =
        write_tensor_pack((Kamerton._engine_tensor_record("target", fixture.target),))
    pred_cfg = _shipping_cfg(
        fixture.configuration;
        workload = WorkloadConfiguration(batch_size = 1, loss_identity = nothing),
        optimizer = nothing,
    )
    pred_doc = Kamerton._parse_json(serialize_configuration(pred_cfg))
    fwd_req, fwd_payloads = _shipping_wire_request(
        "forward",
        execution,
        pred_doc,
        (param_row, ("input", pack, "input.tensorpack", in_bytes)),
        _shipping_output_decls((("output", pack),)),
    )
    fwd_res = _shipping_exec(executor, fwd_req, fwd_payloads)
    @test fwd_res.exit_code == 0

    ctrl_bytes = Kamerton._canonical_json(
        Dict("schema" => "kamerton.forward-sequence-control/v1", "forward_count" => 3),
    )
    seq_req, seq_payloads = _shipping_wire_request(
        "forward",
        execution,
        pred_doc,
        (
            param_row,
            ("step_00000000_input", pack, "step_00000000_input.tensorpack", in_bytes),
            ("step_00000001_input", pack, "step_00000001_input.tensorpack", in2_bytes),
            ("forward_sequence_control", protocol_json, "ctrl.json", ctrl_bytes),
        ),
        _shipping_output_decls((("output", pack),)),
    )
    seq_res = _shipping_exec(executor, seq_req, seq_payloads)
    @test seq_res.exit_code == 0 &&
          only(seq_res.outputs).bytes == only(fwd_res.outputs).bytes
    return (; base_rows, param_row, in_bytes, tgt_bytes, pred_cfg, fwd_res, init_cfg)
end

function _checked_shipping_forward_cache(executor, execution, cfg_doc, phase, pair_rows)
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    dump_req, dump_payloads = _shipping_wire_request(
        "forward",
        execution,
        cfg_doc,
        pair_rows,
        _shipping_output_decls((
            ("output", pack),
            ("loss", pack),
            ("activation_cache", pack),
        )),
    )
    dump_res = _shipping_exec(executor, dump_req, dump_payloads)
    @test dump_res.exit_code == 0
    dump_out = _shipping_output_map(dump_res)
    @test dump_out["output"].bytes == only(phase.fwd_res.outputs).bytes

    cache_rows = (
        ("activation_cache", pack, "cache.tensorpack", dump_out["activation_cache"].bytes),
        (
            "activation_cache_report",
            protocol_json,
            "cache_report.json",
            dump_res.report_bytes,
        ),
    )
    da_req, da_payloads = _shipping_wire_request(
        "dump-activations",
        execution,
        Kamerton._parse_json(serialize_configuration(phase.init_cfg)),
        cache_rows,
        _shipping_output_decls((("activation_cache", pack),)),
    )
    da_res = _shipping_exec(executor, da_req, da_payloads)
    @test da_res.exit_code == 0 &&
          only(da_res.outputs).bytes == dump_out["activation_cache"].bytes
    return dump_res, cache_rows
end

function _assert_shipping_cache_and_backward_verbs(
    executor,
    fixture,
    phase;
    is_reactant::Bool,
)
    execution = fixture.configuration.execution_configuration
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    cfg_doc = Kamerton._parse_json(serialize_configuration(fixture.configuration))
    pair_rows = (
        phase.param_row,
        ("input", pack, "input.tensorpack", phase.in_bytes),
        ("target", pack, "target.tensorpack", phase.tgt_bytes),
    )
    dump_res, cache_rows =
        _checked_shipping_forward_cache(executor, execution, cfg_doc, phase, pair_rows)

    bwd_out_decls =
        _shipping_output_decls((("backward_output", pack), ("gradient_snapshot", pack)))
    bwd_req, bwd_payloads =
        _shipping_wire_request("backward", execution, cfg_doc, pair_rows, bwd_out_decls)
    bwd_res = _shipping_exec(executor, bwd_req, bwd_payloads)
    @test bwd_res.exit_code == 0
    bwd_out = _shipping_output_map(bwd_res)

    # The cache bytes are genuine. Only their identity in the purported producing report is wrong.
    forged_report = _shipping_report_dict(dump_res)
    rows = [Dict{String,Any}(row.members) for row in forged_report["outputs"]]
    cache_receipt = only(row for row in rows if row["name"] == "activation_cache")
    cache_receipt["sha256"] = repeat("0", 64)
    forged_report["outputs"] = rows
    bad_request, bad_inputs = _shipping_wire_request(
        "backward-from-cache",
        execution,
        cfg_doc,
        (
            phase.param_row,
            ("target", pack, "target.tensorpack", phase.tgt_bytes),
            cache_rows[1],
            (
                "activation_cache_report",
                protocol_json,
                "cache_report.json",
                Kamerton._canonical_json(forged_report),
            ),
        ),
        bwd_out_decls,
    )
    refused = _shipping_exec(executor, bad_request, bad_inputs)
    @test refused.exit_code == 2 && isempty(refused.outputs)
    @test occursin("cache is not the original producer payload", refused.report_bytes)

    # Retrying the untouched cache remains valid; the refused request must not poison it.
    cbwd_req, cbwd_payloads = _shipping_wire_request(
        "backward-from-cache",
        execution,
        cfg_doc,
        (
            phase.param_row,
            ("target", pack, "target.tensorpack", phase.tgt_bytes),
            cache_rows...,
        ),
        bwd_out_decls,
    )
    cbwd_res = _shipping_exec(executor, cbwd_req, cbwd_payloads)
    cbwd_res2 = _shipping_exec(executor, cbwd_req, cbwd_payloads)
    @test cbwd_res.exit_code == 0 && cbwd_res2.exit_code == 0
    _assert_shipping_cached_backward_parity(
        bwd_out,
        _shipping_output_map(cbwd_res),
        _shipping_output_map(cbwd_res2);
        is_reactant,
    )
    return (; cfg_doc, bwd_res, bwd_out)
end

function _assert_shipping_apply_and_train_verbs(executor, fixture, phase, bwd_phase)
    execution = fixture.configuration.execution_configuration
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    apply_rows = vcat(
        phase.base_rows,
        Any[
            (
                "gradient_snapshot",
                pack,
                "grad.tensorpack",
                bwd_phase.bwd_out["gradient_snapshot"].bytes,
            ),
            (
                "gradient_snapshot_report",
                protocol_json,
                "grad_report.json",
                bwd_phase.bwd_res.report_bytes,
            ),
        ],
    )
    apply_req, apply_payloads = _shipping_wire_request(
        "apply-optimizer",
        execution,
        bwd_phase.cfg_doc,
        apply_rows,
        _shipping_output_decls(Kamerton._RUNNER_APPLY_OUTPUTS),
    )
    @test _shipping_exec(executor, apply_req, apply_payloads).exit_code == 0

    ts_rows = vcat(
        phase.base_rows,
        Any[
            ("input", pack, "input.tensorpack", phase.in_bytes),
            ("target", pack, "target.tensorpack", phase.tgt_bytes),
        ],
    )
    ts_req, ts_payloads = _shipping_wire_request(
        "train-step",
        execution,
        bwd_phase.cfg_doc,
        ts_rows,
        _shipping_output_decls(Kamerton._RUNNER_TRAIN_STEP_OUTPUTS),
    )
    ts_res = _shipping_exec(executor, ts_req, ts_payloads)
    @test ts_res.exit_code == 0 && length(ts_res.outputs) == 7
    ts_out = _shipping_output_map(ts_res)
    @test ts_out["output"].bytes == only(phase.fwd_res.outputs).bytes
    @test ts_out["backward_output"].bytes == bwd_phase.bwd_out["backward_output"].bytes
    @test ts_out["gradient_snapshot"].bytes == bwd_phase.bwd_out["gradient_snapshot"].bytes

    train_rows = vcat(phase.base_rows, _native_train_step_rows(fixture, (1, 2)))
    train_req, train_payloads =
        _native_train_wire_request(fixture.configuration, train_rows)
    train_res = _shipping_exec(executor, train_req, train_payloads)
    @test train_res.exit_code == 0
    train_prov = Dict(_shipping_report_dict(train_res)["provenance"].members)
    @test length(train_prov["train_steps"]) == 2
    @test Dict(Dict(train_prov["update_evidence"].members)["after"].members)["update_count"] ==
          "2"
    return train_res
end

function _assert_shipping_reset_and_selftest(
    executor,
    fixture,
    phase,
    train_res;
    expect_selftest_roster::Bool,
)
    execution = fixture.configuration.execution_configuration
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    pjson = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    sid = Kamerton._RUNNER_OPTIMIZER_STATE_IDENTITY
    tout = _shipping_output_map(train_res)
    rsel = Kamerton._canonical_json(
        Dict(
            "selected_coordinates" =>
                [Dict("block_number" => "0", "intermediate_index" => "0")],
        ),
    )
    reset_rows = Any[
        ("parameters", pack, "parameters.tensorpack", tout["next_parameters"].bytes),
        (
            "optimizer_state",
            sid,
            "optimizer_state.json",
            tout["next_optimizer_state"].bytes,
        ),
        (
            "optimizer_state_tensorpack",
            pack,
            "optimizer_state.tensorpack",
            tout["next_optimizer_state_tensorpack"].bytes,
        ),
        (
            "neuron_reset_ledger",
            sid,
            "neuron_reset_ledger.json",
            tout["next_neuron_reset_ledger"].bytes,
        ),
        phase.base_rows[6],
        ("parameter_state_report", pjson, "state_report.json", train_res.report_bytes),
        ("reset_selection", pjson, "reset_selection.json", rsel),
    ]
    reset_req, reset_payloads = _shipping_wire_request(
        "reset-neurons",
        execution,
        Kamerton._parse_json(serialize_configuration(phase.init_cfg)),
        reset_rows,
        _shipping_output_decls(Kamerton._RUNNER_RESET_OUTPUTS),
    )
    reset_res = _shipping_exec(executor, reset_req, reset_payloads)
    @test reset_res.exit_code == 0 && length(reset_res.outputs) == 5

    st_req, _ = _shipping_wire_request("selftest", execution, Dict{String,Any}(), (), ())
    st_res = _shipping_exec(executor, st_req, ())
    st_report = _shipping_report_dict(st_res)
    st_err = Dict(st_report["error"].members)
    @test st_res.exit_code == 1
    if expect_selftest_roster
        @test st_err["reason_code"] == "selftest_no_evidence"
        proof = Dict(Dict(st_report["provenance"].members)["selftest"].members)
        rows = [Dict(v.members) for v in proof["results"]]
        @test length(rows) == 6
        @test count(r -> r["verdict"] == "pass", rows) == 4
        @test count(r -> r["verdict"] == "no_evidence", rows) == 2
    else
        @test occursin("blockwise_q8", st_err["message"])
    end
    return nothing
end

function assert_shipping_runner_all_verbs(
    executor,
    execution;
    is_reactant::Bool = false,
    expect_selftest_roster::Bool = true,
)
    fixture = _native_cyclic_training_fixture(execution)
    _assert_shipping_capabilities(executor, execution; is_reactant)
    phase = _assert_shipping_init_and_forward_verbs(executor, fixture)
    execution.compute_dtype === :bf16 &&
        assert_two_block_forward_reports(executor, execution)
    execution.compute_dtype === :bf16 && assert_frozen_batch_source_identity(fixture)
    bwd_phase =
        _assert_shipping_cache_and_backward_verbs(executor, fixture, phase; is_reactant)
    train_res = _assert_shipping_apply_and_train_verbs(executor, fixture, phase, bwd_phase)
    _assert_shipping_reset_and_selftest(
        executor,
        fixture,
        phase,
        train_res;
        expect_selftest_roster,
    )
    assert_native_cyclic_training_session(executor, execution)
    return nothing
end

isdefined(@__MODULE__, :assert_shipping_runner_refusals) ||
    include("shipping_runner_refusal_controls.jl")
