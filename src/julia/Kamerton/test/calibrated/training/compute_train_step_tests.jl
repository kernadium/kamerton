# Whole-step compiled training parity, sticky bad-step-between-good-steps rollback,
# resident reset-neurons, and canonical TOL-001 multi-step trajectory tests.

isdefined(@__MODULE__, :_train_test_fixture) || include("compute_train_step_support.jl")
isdefined(@__MODULE__, :assert_compute_train_admission_controls) ||
    include("compute_train_admission_tests.jl")
isdefined(@__MODULE__, :_assert_compute_train_failure_controls) ||
    include("compute_train_failure_controls.jl")

function assert_compute_train_multistep_parity(
    backend;
    optimizer_variant::Symbol = :adamw32,
)
    is_reactant = Kamerton.backend_capabilities(backend).backend_kind === :reactant
    for (loss_identity, output_bias, frozen) in (
        (:mean_squared_error, true, UInt64[]),
        (:softmax_cross_entropy, false, UInt64[0, 5]),
    )
        fixture = _train_test_fixture(optimizer_variant; loss_identity, output_bias)
        freeze = Kamerton.OptimizerFreezeSelection(fixture.model, frozen)

        owner1 = _train_load_owner(backend, fixture)
        batches1, ids1 = _train_test_batches(owner1)
        Kamerton.compute_train_run!(
            owner1,
            batches1,
            freeze;
            count = 1,
            batch_identities = ids1,
        )
        ref1 = _train_reference_step_by_step(owner1, fixture, batches1, ids1, freeze, 1)
        @test reinterpret(UInt32, Kamerton.compute_train_read_last_loss(owner1)) ==
              reinterpret(UInt32, ref1.last_loss)
        _assert_dumped_states_bit_exact(Kamerton.compute_train_dump_state(owner1), ref1)

        owner = _train_load_owner(backend, fixture)
        batches, ids = _train_test_batches(owner)
        run_res = Kamerton.compute_train_run!(
            owner,
            batches,
            freeze;
            count = 3,
            batch_identities = ids,
        )
        @test run_res.completed_steps == 3 && run_res.total_steps == 3
        @test owner.transfer_counts.full_payload_uploads == UInt64(1)
        @test owner.transfer_counts.full_payload_downloads == UInt64(0)
        @test owner.transfer_counts.status_word_reads == UInt64(1)
        @test owner.transfer_counts.loss_scalar_reads == UInt64(0)
        loss_val = Kamerton.compute_train_read_last_loss(owner)
        @test owner.transfer_counts.loss_scalar_reads == UInt64(1)
        dumped = Kamerton.compute_train_dump_state(owner)
        @test owner.transfer_counts.full_payload_downloads == UInt64(1)
        unrolled = _train_unrolled_steps(backend, fixture, freeze, 3)
        @test reinterpret(UInt32, loss_val) == reinterpret(UInt32, unrolled.last_loss)
        _assert_dumped_states_bit_exact(dumped, unrolled)
        if !is_reactant
            ref = _train_reference_step_by_step(owner, fixture, batches, ids, freeze, 3)
            @test reinterpret(UInt32, loss_val) == reinterpret(UInt32, ref.last_loss)
            _assert_dumped_states_bit_exact(dumped, ref)
        end
    end
    return nothing
end

function _assert_planted_bad_run_matches(
    backend,
    fixture,
    build_batches::Function,
    freeze,
    expected_completed::Int,
    expected_dump,
    expected_loss::Union{Nothing,Float32},
)
    owner = _train_load_owner(backend, fixture)
    batches, ids = build_batches(owner)
    err = captured_test_failure(
        () -> Kamerton.compute_train_run!(
            owner,
            batches,
            freeze;
            count = length(batches),
            batch_identities = ids,
        ),
    )
    @test err isa OptimizerError
    @test err.code === :nonfinite_update
    @test occursin("after $(expected_completed) completed steps", err.message)
    @test owner.transfer_counts.status_word_reads == UInt64(1)
    @test owner.transfer_counts.full_payload_uploads == UInt64(1)
    @test owner.transfer_counts.full_payload_downloads == UInt64(0)
    @test owner.step_cursor == UInt64(expected_completed)
    @test owner.optimizer_state.update_count == UInt64(expected_completed)
    @test owner.optimizer_state.parameter_generation_id ==
          expected_dump.parameter_registry.parameter_generation_id
    _assert_owner_retired(owner, first(batches), freeze, fixture)
    raw_dump = _train_raw_dump_owner_buffers(backend, fixture, owner)
    if expected_loss !== nothing
        @test reinterpret(UInt32, raw_dump.last_loss) == reinterpret(UInt32, expected_loss)
    end
    _assert_dumped_states_bit_exact(raw_dump, expected_dump)
    return nothing
end

function assert_compute_train_sticky_bad_step_between_good_steps(
    backend;
    optimizer_variant::Symbol = :adamw32,
)
    fixture = _train_test_fixture(optimizer_variant; seed = 23)
    freeze = Kamerton.OptimizerFreezeSelection(fixture.model, UInt64[0])
    ref_owner = _train_load_owner(backend, fixture)
    ref_batches, ref_ids = _train_test_batches(ref_owner)
    Kamerton.compute_train_run!(
        ref_owner,
        (ref_batches[1],),
        freeze;
        count = 1,
        batch_identities = (ref_ids[1],),
    )
    ref_loss = Kamerton.compute_train_read_last_loss(ref_owner)
    ref_dump = Kamerton.compute_train_dump_state(ref_owner)
    for bad_idx in (1, 2)
        _assert_planted_bad_run_matches(
            backend,
            fixture,
            owner -> begin
                good_batches, good_ids = _train_test_batches(owner)
                bad_pair = _train_planted_nonfinite_batches(owner)
                bad_batch = bad_pair[bad_idx]
                bad_id = (;
                    input_sha256 = bad_batch.input_sha256,
                    target_sha256 = bad_batch.target_sha256,
                )
                return (good_batches[1], bad_batch, good_batches[2]),
                (good_ids[1], bad_id, good_ids[2])
            end,
            freeze,
            1,
            ref_dump,
            ref_loss,
        )
    end
    _assert_planted_bad_run_matches(
        backend,
        fixture,
        owner -> begin
            good_batches, good_ids = _train_test_batches(owner)
            nan_batch, _ = _train_planted_nonfinite_batches(owner)
            nan_id = (;
                input_sha256 = nan_batch.input_sha256,
                target_sha256 = nan_batch.target_sha256,
            )
            return (nan_batch, good_batches[2]), (nan_id, good_ids[2])
        end,
        freeze,
        0,
        (;
            parameter_registry = fixture.params,
            state_and_ledger = fixture.state_and_ledger,
        ),
        nothing,
    )
    return nothing
end

function _train_reset_authorities(
    fixture,
    pre_dump,
    ledger_payload::Vector{UInt8};
    gen_override::Union{Nothing,String} = nothing,
)
    cfg_sha = bytes2hex(Kamerton.sha256(Kamerton.serialize_configuration(fixture.cfg)))
    return cfg_sha,
    Kamerton.OptimizerResetAuthorityValues(;
        configuration_identity = Kamerton.CONFIGURATION_CONTRACT_ID,
        configuration_sha256 = cfg_sha,
        current_parameter_generation_id = something(
            gen_override,
            pre_dump.parameter_registry.parameter_generation_id.value,
        ),
        parameter_seed_identity = "0x" * string(
            fixture.init_rec.parameter_seed;
            base = 16,
            pad = 16,
        ),
        generation_ledger_sha256 = bytes2hex(Kamerton.sha256(ledger_payload)),
        initialization_event_identity_sha256 = fixture.init_rec.sha256,
        action_identity_sha256 = "aa"^32,
        neuron_reset_prng_identity = Kamerton._consumed_versions()["spec_versions"]["neuron_reset_prng"],
    )
end

function assert_compute_train_reset_neurons(backend; optimizer_variant::Symbol = :adamw32)
    fixture = _train_test_fixture(optimizer_variant; seed = 29)
    freeze = Kamerton.OptimizerFreezeSelection(fixture.model)
    owner = _train_load_owner(backend, fixture)
    batches, ids = _train_test_batches(owner)
    Kamerton.compute_train_run!(owner, batches, freeze; count = 2, batch_identities = ids)
    pre_dump = Kamerton.compute_train_dump_state(owner)
    ledger_payload = Kamerton._encode_neuron_reset_ledger(
        fixture.model,
        pre_dump.state_and_ledger.neuron_reset_generation_ledger,
    )
    cfg_sha, authorities = _train_reset_authorities(fixture, pre_dump, ledger_payload)
    _, stale_auth =
        _train_reset_authorities(fixture, pre_dump, ledger_payload; gen_override = "ff"^32)
    provider = Kamerton._InitializationResetMaterialProvider(fixture.cfg, fixture.init_rec)
    coords =
        (Kamerton.OptimizerResetCoordinate(0, 2), Kamerton.OptimizerResetCoordinate(1, 4))
    stale_err = captured_test_failure(
        () ->
            Kamerton.compute_train_reset_neurons!(owner, coords, stale_auth, provider),
    )
    @test stale_err isa OptimizerError
    _assert_dumped_states_bit_exact(Kamerton.compute_train_dump_state(owner), pre_dump)
    cand = Kamerton.compute_train_reset_neurons!(owner, coords, authorities, provider)
    host_req = Kamerton.OptimizerResetRequest(
        pre_dump.parameter_registry,
        pre_dump.state_and_ledger,
        coords,
        ledger_payload,
        authorities,
    )
    ref_cand =
        Kamerton.reset_state(fixture.model, fixture.opt_cfg, cfg_sha, host_req, provider)
    @test cand.generation_ledger_payload == ref_cand.generation_ledger_payload
    @test cand.event_payload == ref_cand.event_payload
    @test owner.optimizer_state.update_count == UInt64(2)
    @test owner.optimizer_state.parameter_generation_id ==
          ref_cand.parameter_registry.parameter_generation_id
    _assert_dumped_states_bit_exact(Kamerton.compute_train_dump_state(owner), ref_cand)
    _assert_reset_ledger_admission_refusals(backend, fixture, ref_cand)
    Kamerton.compute_train_run!(owner, batches, freeze; count = 2, batch_identities = ids)
    after_unrolled = _train_unrolled_steps(
        backend,
        fixture,
        freeze,
        2;
        start_params = ref_cand.parameter_registry,
        start_state = ref_cand.state_and_ledger,
        last_reset_event = ref_cand,
    )
    post_dump = Kamerton.compute_train_dump_state(owner)
    _assert_dumped_states_bit_exact(post_dump, after_unrolled)
    if Kamerton.backend_capabilities(backend).backend_kind !== :reactant
        after_ref = _train_reference_step_by_step(
            owner,
            fixture,
            batches,
            ids,
            freeze,
            2;
            start_params = ref_cand.parameter_registry,
            start_state = ref_cand.state_and_ledger,
            last_reset_event = ref_cand,
        )
        _assert_dumped_states_bit_exact(post_dump, after_ref)
    end
    return nothing
end

function _train_calibrated_roster_bundle(fix1)
    cfg = fix1.configuration
    model = cfg.model_configuration
    ctx, src = fix1.context, fix1.source
    admitted1, _ = _suite_build_optimizer_request(fix1, 1)
    init_ref = src.artifacts["initialization_record"]
    init_bytes = Kamerton._runner_selftest_bytes(ctx.suite_root, init_ref)
    init_rec = decode_initialization_record(
        init_bytes;
        expected_byte_count = length(init_bytes),
        expected_sha256 = init_ref["sha256"],
    )
    input_art =
        Kamerton._runner_selftest_payload(ctx, src.artifacts["logical_input"], "input")
    target_art =
        Kamerton._runner_selftest_payload(ctx, src.artifacts["logical_target"], "target")
    load_freeze(key) = Kamerton._runner_freeze_selection(
        model,
        Kamerton._runner_selftest_payload(ctx, src.artifacts[key], "freeze_selection"),
    )
    return (;
        cfg,
        admitted1,
        init_rec,
        input_art,
        target_art,
        freeze1 = load_freeze("apply01_freeze_selection"),
        freeze2 = load_freeze("apply02_freeze_selection"),
        id_pair = (;
            input_sha256 = src.artifacts["logical_input"]["sha256"],
            target_sha256 = src.artifacts["logical_target"]["sha256"],
        ),
    )
end

function assert_compute_train_calibrated_tol001(backend, rosters = ("2a", "2b"))
    execution = calibrated_execution_for_backend(backend)
    for roster in rosters
        fix1 = calibrated_optimizer_fixture(roster, "apply01", execution)
        fix2 = calibrated_optimizer_fixture(roster, "apply02", execution)
        b = _train_calibrated_roster_bundle(fix1)
        owner = Kamerton.compute_load_training(
            backend,
            b.cfg,
            b.admitted1.parameters,
            b.admitted1.state;
            initialization = b.init_rec,
        )
        batch = Kamerton.compute_place_training_batch(owner, b.input_art, b.target_art)
        Kamerton.compute_train_run!(
            owner,
            (batch,),
            b.freeze1;
            count = 1,
            batch_identities = (b.id_pair,),
        )
        Kamerton.compute_train_run!(
            owner,
            (batch,),
            b.freeze2;
            count = 1,
            batch_identities = (b.id_pair,),
        )
        dumped = Kamerton.compute_train_dump_state(owner)
        judged = only(
            calibrated_optimizer_judge((calibrated_optimizer_phase_input(fix2, dumped),)),
        )
        rows = Tuple(Dict(v.members) for v in judged["comparisons"])
        @test Dict(judged["judge_source_identity"].members)["norm2.py"] ==
              CALIBRATED_NORM2_SOURCE_SHA256
        @test isempty(judged["exact_failure_reason_ids"])
        @test !isempty(rows)
        @test count(row -> _suite_classify_comparison_row(row) === :fail, rows) == 0
    end
    return nothing
end

function _assert_recorded_steps_bad_step_rollback(backend)
    bad_fix = _train_test_fixture(:adamw32; seed = 71)
    freeze = Kamerton.OptimizerFreezeSelection(bad_fix.model)
    bad_owner = _train_load_owner(backend, bad_fix)
    good_owner = _train_load_owner(backend, bad_fix)
    (x1, t1), _ = _train_test_source_views(:mean_squared_error)
    overflow_tgt = _train_f32_tensor_view(Float32[1.0f22 0.0f0 0.0f0; 0.0f0 0.0f0 0.0f0])
    good_slot = Kamerton.compute_place_training_batch(bad_owner, x1, t1)
    bad_slot = Kamerton.compute_place_training_batch(bad_owner, x1, overflow_tgt)
    ref_slot = Kamerton.compute_place_training_batch(good_owner, x1, t1)
    Kamerton.compute_train_run!(good_owner, (ref_slot,), freeze; count = 2)
    fail_err = captured_test_failure(
        () -> Kamerton.compute_train_run!(
            bad_owner,
            (good_slot, good_slot, bad_slot, good_slot),
            freeze;
            count = 4,
            record_step_losses = true,
        ),
    )
    @test fail_err isa OptimizerError && fail_err.code === :nonfinite_update
    @test occursin("step 3", fail_err.message) && occursin("2 completed", fail_err.message)
    @test bad_owner.retired == true
    @test bad_owner.step_cursor == UInt64(2)
    @test bad_owner.transfer_counts.loss_scalar_reads == UInt64(0)
    @test bad_owner.optimizer_state.parameter_generation_id ==
          good_owner.optimizer_state.parameter_generation_id
    return nothing
end

function assert_compute_train_recorded_steps_and_prepare(backend)
    variants =
        Kamerton.compute_blockwise_q8_refusal(backend) === nothing ?
        (:adamw32, :hybrid_blockwise_adamw8bit) : (:adamw32,)
    for variant in variants, loss_id in (:mean_squared_error, :softmax_cross_entropy)
        fixture = _train_test_fixture(variant; loss_identity = loss_id, seed = 67)
        freeze = Kamerton.OptimizerFreezeSelection(fixture.model, (UInt64(0),))
        owner = _train_load_owner(backend, fixture)
        ref_owner = _train_load_owner(backend, fixture)
        Kamerton.compute_prepare_training_step!(owner, freeze)
        @test owner.optimizer_state.update_count == UInt64(0)
        @test owner.step_cursor == UInt64(0)
        @test owner.last_incoming_parameter_generation_id === nothing
        @test isempty(owner._staged_batches)

        batches, ids = _train_test_batches(owner)
        ref_batches, _ = _train_test_batches(ref_owner)
        start_gen = owner.optimizer_state.parameter_generation_id.value
        res = Kamerton.compute_train_run!(
            owner,
            batches,
            freeze;
            count = 4,
            batch_identities = ids,
            record_step_losses = true,
        )
        @test res.completed_steps == 4 && res.total_steps == 4
        @test length(res.step_records) == 4
        @test owner.transfer_counts.status_word_reads == UInt64(1)
        @test owner.transfer_counts.loss_scalar_reads == UInt64(1)
        @test owner.transfer_counts.full_payload_uploads == UInt64(1)
        @test owner.transfer_counts.full_payload_downloads == UInt64(0)

        prev_gen = start_gen
        for step = 1:4
            slot = mod1(step, length(ref_batches))
            ref_res = Kamerton.compute_train_run!(
                ref_owner,
                (ref_batches[slot],),
                freeze;
                count = 1,
            )
            ref_loss = Kamerton.compute_train_read_last_loss(ref_owner)
            rec = res.step_records[step]
            @test rec.incoming_parameter_generation_id == prev_gen
            @test rec.outgoing_parameter_generation_id ==
                  ref_res.parameter_generation_id.value
            @test reinterpret(UInt32, rec.loss) == reinterpret(UInt32, ref_loss)
            prev_gen = rec.outgoing_parameter_generation_id
        end
        @test owner.last_incoming_parameter_generation_id ==
              res.step_records[4].incoming_parameter_generation_id
        @test res.parameter_generation_id.value == prev_gen
        _assert_dumped_states_bit_exact(
            Kamerton.compute_train_dump_state(owner),
            Kamerton.compute_train_dump_state(ref_owner),
        )
    end
    _assert_recorded_steps_bad_step_rollback(backend)
    return nothing
end
