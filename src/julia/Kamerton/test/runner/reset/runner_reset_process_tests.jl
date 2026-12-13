@testset "Should publish a graph-only post-reset reverse capture when backward runs over the retained starting parameters [$roster_id/$numeric_mode $apply_id]" for (
        roster_id,
        numeric_mode,
    ) in ADOPTION_CELLS,
    apply_id in ("apply03", "apply04")
    # Given: the golden apply-3 or apply-4 starting parameters, which no producer report binds
    golden = train_step_golden_cell(roster_id, numeric_mode)
    configuration = apply_configuration(golden, roster_id, numeric_mode)

    # When: a bare backward reads them
    run =
        adoption_backward(golden, configuration, golden["$(apply_id)_starting_parameters"])

    # Then: the graph-only capture claims no training generation and matches the golden reverse schema; distances are diagnostic.
    snapshot = adoption_snapshot(run.published["report.json"])
    @test run.exit_code == 0 &&
          snapshot["parameter_generation_id"] == snapshot["parameter_fingerprint_sha256"]
    backward = train_step_records(run.published["backward_output.tensorpack"])
    expected = train_step_records(golden["$(apply_id)_expected_backward"])
    assert_backward_output_schema(backward, expected)
    train_step_evidence(
        "$roster_id/$numeric_mode $apply_id-isolated backward",
        backward,
        expected,
    )
end

@testset "Should judge the bf16 post-reset reverse store when backward runs over the retained starting parameters [$roster_id/bf16 $apply_id]" for roster_id in
                                                                                                                                                   ADOPTION_ROSTERS,
    apply_id in ("apply03", "apply04")
    # Given: the bf16 golden apply-3 or apply-4 starting parameters covered by an existing cell stamp
    golden = train_step_golden_cell(roster_id, "bf16")
    configuration = apply_configuration(golden, roster_id, "bf16")

    # When: a bare backward publishes backward_output.tensorpack for the stamped bf16 cell
    run =
        adoption_backward(golden, configuration, golden["$(apply_id)_starting_parameters"])

    # Then: the stamped canonical comparator judges the bf16 reverse input_gradient store.
    @test run.exit_code == 0
    backward = train_step_records(run.published["backward_output.tensorpack"])
    assert_stamped_backward_input(roster_id, apply_id, backward["input_gradient"])
end

@testset "Should reproduce the in-process reset bytes when a fresh host process answers" begin
    # Given: golden cell 2a in bf16, applies 1 and 2 through the verbs, and the reset request files
    golden = train_step_golden_cell("2a", "bf16")
    configuration, applied2 = reset_prefix(golden, "2a", "bf16")
    next(name) = applied2.published[name]
    request, sources = apply_request(
        "reset-neurons",
        reset_configuration(configuration),
        (
            ("parameters", TRAIN_STEP_PACK, next("next_parameters.tensorpack")),
            ("optimizer_state", TRAIN_STEP_STATE, next("next_optimizer_state.json")),
            (
                "optimizer_state_tensorpack",
                TRAIN_STEP_PACK,
                next("next_optimizer_state_tensorpack.tensorpack"),
            ),
            (
                "neuron_reset_ledger",
                TRAIN_STEP_STATE,
                next("next_neuron_reset_ledger.json"),
            ),
            ("initialization_record", APPLY_RECORD, golden["initialization_record"]),
            ("reset_selection", APPLY_JSON, reset_selection(golden)),
            ("parameter_state_report", APPLY_JSON, next("report.json")),
        ),
        RESET_NEXT,
    )
    # When: the executable adapter runs the same files in a fresh process
    result = run_fresh_host_runner_case("reset-neurons", request, sources, train_step_run)

    # Then: no prose on either stream, and every published byte equals the in-process run
    @test result.expected.exit_code == 0 && result.process.exit_code == 0
    @test isempty(result.process.stdout) && isempty(result.process.stderr)
    @test result.actual == result.expected.published
end
