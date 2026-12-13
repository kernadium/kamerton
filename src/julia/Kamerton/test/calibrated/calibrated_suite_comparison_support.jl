# Shared optimizer evaluation, verdict tallying, negative controls, and 6-scenario suite runner.
isdefined(@__MODULE__, :eval_calibrated_graph_phase) ||
    include("calibrated_suite_graph_support.jl")

const _SUITE_ROSTERS = ("1a", "1b", "1-adv", "2a", "2b", "3")

const _SUITE_OPTIMIZER_PHASES =
    (("1-adv", 1), ((roster, index) for roster in ("2a", "2b", "3") for index = 1:4)...)

"""Derive expected per-scenario `(pass, control_gap, total)` counts from calibration.json."""
function expected_calibration_counts(;
    source_root::AbstractString = INITIALIZATION_REPOSITORY_ROOT,
    forward_role_keys::Union{Nothing,Set{Tuple{String,String,String}}} = nothing,
)
    path = joinpath(source_root, "spec", "assets", "tolerance", "calibration.json")
    document = Dict(Kamerton._parse_json(read(path)).members)
    graph_counts = Dict{String,Vector{Int}}()
    opt_counts = Dict{String,Vector{Int}}()
    for raw_row in document["rows"]
        row = Dict(raw_row.members)
        ident = row["identity"]
        String(ident[3]) == "bf16" || continue
        roster = String(ident[2])
        phase = String(ident[4])
        subject = String(ident[5])
        role = String(ident[6])
        met = row["control_screen_met"] === true
        if subject == "graph"
            if forward_role_keys === nothing || (roster, phase, role) in forward_role_keys
                slot = get!(graph_counts, roster) do
                    [0, 0, 0]
                end
                slot[met ? 1 : 2] += 1
                slot[3] += 1
            end
        elseif subject in ("masters", "moments", "cohort")
            slot = get!(opt_counts, roster) do
                [0, 0, 0]
            end
            slot[met ? 1 : 2] += 1
            slot[3] += 1
        else
            error("unexpected calibration.json subject: $subject")
        end
    end
    return (; graph_counts, opt_counts)
end

function _suite_build_optimizer_request(fixture, index::Int)
    core = Kamerton
    ctx = fixture.context
    src = fixture.source
    cfg = fixture.configuration
    phase = fixture.scope.phase_id
    start_refs = Tuple(
        name => src.artifacts[phase*"_starting_"*role] for (name, role) in (
            ("parameters", "parameters"),
            ("optimizer_state", "optimizer_state"),
            ("optimizer_state_tensorpack", "optimizer_state_tensorpack"),
            ("neuron_reset_ledger", "neuron_reset_ledger"),
        )
    )
    admitted = core._runner_selftest_optimizer_state(ctx, cfg, start_refs)
    grad_art = core._runner_selftest_payload(
        ctx,
        src.artifacts[phase*"_expected_gradient_snapshot"],
        "gradient_snapshot",
    )
    grads = core._runner_imported_gradients(
        cfg.model_configuration,
        admitted.parameters,
        grad_art,
    )
    freeze = core._runner_freeze_selection(
        cfg.model_configuration,
        core._runner_selftest_payload(
            ctx,
            src.artifacts[phase*"_freeze_selection"],
            "freeze_selection",
        ),
    )
    init_ref = src.artifacts["initialization_record"]
    init_bytes = core._runner_selftest_bytes(ctx.suite_root, init_ref)
    init_rec = decode_initialization_record(
        init_bytes;
        expected_byte_count = length(init_bytes),
        expected_sha256 = init_ref["sha256"],
    )
    history =
        index >= 3 ?
        core._runner_last_reset_event(
            Dict(
                "last_reset_event" => core._runner_selftest_payload(
                    ctx,
                    src.artifacts["neuron_reset_event"],
                    "last_reset_event",
                ),
            ),
        ) : nothing
    request = core._native_optimizer_request(
        cfg,
        admitted.parameters,
        grads,
        grad_art.reference.sha256,
        src.artifacts["logical_input"]["sha256"],
        src.artifacts["logical_target"]["sha256"],
        admitted.state,
        init_rec,
        freeze;
        last_reset_event = history,
    )
    return admitted, request
end

function eval_calibrated_optimizer_phase(backend, roster::String, index::Int)
    phase = "apply" * lpad(string(index), 2, '0')
    fixture = calibrated_optimizer_fixture(
        roster,
        phase,
        calibrated_execution_for_backend(backend),
    )
    cfg = fixture.configuration
    admitted, req = _suite_build_optimizer_request(fixture, index)
    cand = Kamerton.compute_apply_optimizer_step(
        backend,
        cfg.model_configuration,
        cfg.optimizer_configuration,
        req,
    )
    cand_state = OptimizerStateAndLedger(
        cand.optimizer_state,
        admitted.state.neuron_reset_generation_ledger,
        nothing,
    )
    wrapped =
        (; parameter_registry = cand.parameter_registry, state_and_ledger = cand_state)
    golden_pack = calibrated_optimizer_logical_pack(
        fixture.golden.parameters,
        fixture.golden.state,
        fixture.asset,
    )
    expected_opt_names = Set(
        record.name for record in read_tensor_pack(
            golden_pack;
            expected_sha256 = bytes2hex(Kamerton.sha256(golden_pack)),
            resource_budget = TensorPackResourceBudget(;
                maximum_file_byte_count = length(golden_pack),
                maximum_tensor_count = max(1, length(golden_pack) ÷ 32),
                maximum_total_payload_byte_count = length(golden_pack),
            ),
        )
    )
    return (;
        transport = calibrated_optimizer_phase_input(fixture, wrapped),
        expected_opt_names,
    )
end

function _suite_phase_exact_failures(result, phase_kind::Symbol)
    if phase_kind === :optimizer
        haskey(result, "exact_failure_reason_ids") ||
            error("optimizer judge response missing required exact_failure_reason_ids")
        return result["exact_failure_reason_ids"]
    elseif phase_kind === :graph
        haskey(result, "direction") ||
            error("graph judge response missing required direction")
        haskey(result, "exact_failure_reason_ids") &&
            error("graph judge response unexpectedly carried exact_failure_reason_ids")
        return ()
    end
    error("unsupported calibrated phase_kind: $phase_kind")
end

function _suite_classify_comparison_row(row)
    haskey(row, "status") || error("canonical judge comparison row missing status")
    status = row["status"]
    status == "pass" && return :pass
    if status == "no_evidence"
        haskey(row, "reason_id") ||
            error("canonical judge no_evidence row missing reason_id")
        return row["reason_id"] == "calibrated_required_control_evidence" ? :gap : :fail
    end
    return :fail
end

function _suite_classify_phase_verdicts(
    result,
    expected_names::Set{String},
    name_field::String,
    phase_kind::Symbol,
)
    norm2_sha = Dict(result["judge_source_identity"].members)["norm2.py"]
    exact_failures = _suite_phase_exact_failures(result, phase_kind)
    rows = Tuple(Dict(v.members) for v in result["comparisons"])
    judged_names = Set(String(row[name_field]) for row in rows)
    keyset_exact = length(rows) == length(expected_names) && judged_names == expected_names
    kinds = Tuple(_suite_classify_comparison_row(row) for row in rows)
    pass_count = count(==(:pass), kinds)
    gap_count = count(==(:gap), kinds)
    fail_count = count(==(:fail), kinds)
    return (;
        norm2_sha,
        exact_failures,
        keyset_exact,
        pass_count,
        gap_count,
        fail_count,
        total_count = length(rows),
        status = result["status"],
    )
end

function tally_calibrated_phase_verdicts(
    result,
    expected_names::Set{String},
    name_field::String,
    phase_kind::Symbol,
)
    summary = _suite_classify_phase_verdicts(result, expected_names, name_field, phase_kind)
    @test summary.norm2_sha == CALIBRATED_NORM2_SOURCE_SHA256
    @test isempty(summary.exact_failures)
    @test summary.keyset_exact
    @test summary.fail_count == 0
    @test summary.status == (summary.gap_count > 0 ? "no_evidence" : "pass")
    return summary.pass_count, summary.gap_count, summary.fail_count, summary.total_count
end

function _suite_accumulate_tally!(bucket::Dict{String,Vector{Int}}, roster::String, tally)
    slot = get!(bucket, roster) do
        [0, 0, 0, 0]
    end
    for idx = 1:4
        slot[idx] += tally[idx]
    end
    return nothing
end

function assert_calibrated_manifest_phase_closure()
    expected_graph = Set((roster, phase) for (roster, phase) in CALIBRATED_GRAPH_PHASES)
    expected_opt = Set(
        (roster, "apply" * lpad(string(index), 2, '0')) for
        (roster, index) in _SUITE_OPTIMIZER_PHASES
    )
    manifest_fwd = Set{Tuple{String,String}}()
    manifest_bwd = Set{Tuple{String,String}}()
    manifest_opt = Set{Tuple{String,String}}()
    for roster in _SUITE_ROSTERS
        _, src, _ = calibrated_comparison_case(roster; numeric_mode = "bf16")
        for role in keys(src.artifacts)
            endswith(role, "_expected_forward") &&
                push!(manifest_fwd, (roster, replace(role, "_expected_forward" => "")))
            endswith(role, "_expected_backward") &&
                push!(manifest_bwd, (roster, replace(role, "_expected_backward" => "")))
            endswith(role, "_optimizer_tolerance") &&
                push!(manifest_opt, (roster, replace(role, "_optimizer_tolerance" => "")))
        end
    end
    @test manifest_fwd == expected_graph
    @test manifest_bwd == expected_graph
    @test manifest_opt == expected_opt
    return nothing
end

function _suite_run_negative_controls(first_graph, last_opt)
    neg_graph =
        only(calibrated_graph_judge((_suite_corrupt_graph_forward_transport(first_graph),)))
    neg_graph_summary = _suite_classify_phase_verdicts(
        neg_graph,
        first_graph.exp_fwd_names,
        "stored_name",
        :graph,
    )
    @test neg_graph_summary.keyset_exact && neg_graph_summary.fail_count >= 1
    neg_opt =
        only(calibrated_optimizer_judge((_suite_corrupt_optimizer_transport(last_opt),)))
    neg_opt_summary = _suite_classify_phase_verdicts(
        neg_opt,
        last_opt.expected_opt_names,
        "comparison_id",
        :optimizer,
    )
    @test neg_opt_summary.keyset_exact && neg_opt_summary.fail_count >= 1
    return neg_graph_summary.status, neg_opt_summary.status
end

function _suite_run_graph_phases(backend; include_backward::Bool, use_cache::Bool = false)
    graph_inputs = Any[]
    graph_meta = Any[]
    forward_role_keys = Set{Tuple{String,String,String}}()
    first_graph = nothing
    for (roster, phase) in CALIBRATED_GRAPH_PHASES
        evaluated =
            eval_calibrated_graph_phase(backend, roster, phase; include_backward, use_cache)
        first_graph === nothing && (first_graph = evaluated)
        union!(
            forward_role_keys,
            ((roster, phase, role) for role in evaluated.exp_fwd_names),
        )
        push!(graph_inputs, evaluated.fwd_transport)
        push!(graph_meta, (roster, evaluated.exp_fwd_names))
        if include_backward
            push!(graph_inputs, evaluated.bwd_transport)
            push!(graph_meta, (roster, evaluated.exp_bwd_names))
        end
    end
    graph_results = calibrated_graph_judge(Tuple(graph_inputs))
    graph_by_roster = Dict{String,Vector{Int}}()
    for ((roster, expected_names), result) in zip(graph_meta, graph_results)
        _suite_accumulate_tally!(
            graph_by_roster,
            roster,
            tally_calibrated_phase_verdicts(result, expected_names, "stored_name", :graph),
        )
    end
    return (;
        graph_phase_count = length(graph_results),
        graph_by_roster,
        forward_role_keys,
        first_graph,
    )
end

function _suite_run_optimizer_phases(backend, refuses_q8::Bool, expected_q8_refusal::String)
    opt_phases_executed = Tuple{String,Int}[]
    opt_evals = Any[]
    refused_q8_count = 0
    for (roster, index) in _SUITE_OPTIMIZER_PHASES
        if refuses_q8 && roster == "3"
            err = captured_test_failure(
                () -> eval_calibrated_optimizer_phase(backend, roster, index),
            )
            @test err isa CapabilityRefused
            @test err.message == expected_q8_refusal
            refused_q8_count += 1
        else
            push!(opt_phases_executed, (roster, index))
            push!(opt_evals, eval_calibrated_optimizer_phase(backend, roster, index))
        end
    end
    opt_results = calibrated_optimizer_judge(Tuple(item.transport for item in opt_evals))
    opt_by_roster = Dict{String,Vector{Int}}()
    for ((roster, _), evaluated, result) in zip(opt_phases_executed, opt_evals, opt_results)
        _suite_accumulate_tally!(
            opt_by_roster,
            roster,
            tally_calibrated_phase_verdicts(
                result,
                evaluated.expected_opt_names,
                "comparison_id",
                :optimizer,
            ),
        )
    end
    return (;
        opt_phase_count = length(opt_results),
        refused_q8_count,
        opt_by_roster,
        last_opt = opt_evals[end],
    )
end

function run_calibrated_bf16_suite(
    backend;
    include_backward::Bool = true,
    use_cache::Bool = false,
)
    assert_calibrated_manifest_phase_closure()
    q8_refusal = Kamerton.compute_blockwise_q8_refusal(backend)
    refuses_q8 = q8_refusal !== nothing
    expected_q8_refusal = something(q8_refusal, "")
    graph = _suite_run_graph_phases(backend; include_backward, use_cache)
    opt = _suite_run_optimizer_phases(backend, refuses_q8, expected_q8_refusal)
    neg_graph_status, neg_opt_status =
        _suite_run_negative_controls(graph.first_graph, opt.last_opt)
    return (;
        graph_phase_count = graph.graph_phase_count,
        opt_phase_count = opt.opt_phase_count,
        refused_q8_count = opt.refused_q8_count,
        q8_refused_by_policy = refuses_q8,
        graph_by_roster = graph.graph_by_roster,
        opt_by_roster = opt.opt_by_roster,
        forward_role_keys = graph.forward_role_keys,
        neg_graph_status,
        neg_opt_status,
    )
end

function assert_calibration_closure(suite; include_backward::Bool = true)
    expected = expected_calibration_counts(;
        forward_role_keys = include_backward ? nothing : suite.forward_role_keys,
    )
    roster_set = Set(_SUITE_ROSTERS)
    @test issubset(Set(keys(expected.graph_counts)), roster_set)
    @test issubset(Set(keys(expected.opt_counts)), roster_set)
    @test issubset(Set(keys(suite.graph_by_roster)), roster_set)
    @test issubset(Set(keys(suite.opt_by_roster)), roster_set)
    @test suite.graph_phase_count == (
        include_backward ? 2 * length(CALIBRATED_GRAPH_PHASES) :
        length(CALIBRATED_GRAPH_PHASES)
    )
    expected_refused_q8 = suite.q8_refused_by_policy ? 4 : 0
    @test suite.refused_q8_count == expected_refused_q8
    @test suite.opt_phase_count == length(_SUITE_OPTIMIZER_PHASES) - expected_refused_q8
    total_pass = 0
    total_gap = 0
    total_fail = 0
    total_roles = 0
    expected_pass = 0
    expected_gap = 0
    expected_roles = 0
    for roster in _SUITE_ROSTERS
        gs = get(suite.graph_by_roster, roster, [0, 0, 0, 0])
        os = get(suite.opt_by_roster, roster, [0, 0, 0, 0])
        exp_g = get(expected.graph_counts, roster, [0, 0, 0])
        exp_o =
            (suite.q8_refused_by_policy && roster == "3") ? [0, 0, 0] :
            get(expected.opt_counts, roster, [0, 0, 0])
        @test (gs[1], gs[2], gs[4]) == (exp_g[1], exp_g[2], exp_g[3])
        @test (os[1], os[2], os[4]) == (exp_o[1], exp_o[2], exp_o[3])
        @test gs[3] == 0 && os[3] == 0
        total_pass += gs[1] + os[1]
        total_gap += gs[2] + os[2]
        total_fail += gs[3] + os[3]
        total_roles += gs[4] + os[4]
        expected_pass += exp_g[1] + exp_o[1]
        expected_gap += exp_g[2] + exp_o[2]
        expected_roles += exp_g[3] + exp_o[3]
    end
    @test expected_roles > 0
    @test (total_pass, total_gap, total_fail, total_roles) ==
          (expected_pass, expected_gap, 0, expected_roles)
    @test suite.neg_graph_status == "fail"
    @test suite.neg_opt_status == "fail"
    return (;
        scenario_count = length(suite.graph_by_roster),
        total_pass,
        total_gap,
        total_fail,
        total_roles,
        refused_q8_count = suite.refused_q8_count,
    )
end

assert_six_scenario_totals(suite) =
    assert_calibration_closure(suite; include_backward = true)
