# Admission refusal and distinct-data lineage controls for compute_load_training,
# compute_place_optimizer_state, compute_train_run!, and compute_train_step!.

struct _RefusalPlacementProbeBackend{B<:Kamerton.AbstractComputeBackend} <:
       Kamerton.AbstractComputeBackend
    inner::B
    placements::Base.RefValue{Int}
end

_RefusalPlacementProbeBackend(inner::B) where {B<:Kamerton.AbstractComputeBackend} =
    _RefusalPlacementProbeBackend{B}(inner, Ref(0))

Kamerton.backend_capabilities(b::_RefusalPlacementProbeBackend) =
    Kamerton.backend_capabilities(b.inner)

function Kamerton.backend_array(b::_RefusalPlacementProbeBackend, values::AbstractArray)
    b.placements[] += 1
    return Kamerton.backend_array(b.inner, values)
end

function _assert_refused_before_placement(op::Function, probe, expected_code::Symbol)
    before = probe.placements[]
    err = captured_test_failure(op)
    @test err isa OptimizerError
    @test err.code === expected_code
    @test probe.placements[] == before
    return nothing
end

function _assert_reset_ledger_admission_refusals(backend, fixture, ref_cand)
    probe = _RefusalPlacementProbeBackend(backend)
    ev = ref_cand.event
    bad_seed_event = Kamerton.OptimizerResetEvent(
        ev.action_identity_sha256,
        ev.initialization_event_identity_sha256,
        ev.policy_identity_sha256,
        "0x" * repeat("0", 16),
        ev.optimizer_variant,
        ev.selected_slices,
        ev.pre_parameter_generation_id,
        ev.post_parameter_generation_id,
        ev.pre_generation_ledger_sha256,
        ev.post_generation_ledger_sha256,
    )
    bad_seed_payload = Kamerton._encode_reset_event(bad_seed_event)
    bad_seed_hist = Kamerton._NativeResetHistory(
        bad_seed_event,
        String(copy(bad_seed_payload)),
        bytes2hex(Kamerton.sha256(bad_seed_payload)),
    )
    for (params, state_ledger, reset_arg) in (
        (ref_cand.parameter_registry, ref_cand.state_and_ledger, nothing),
        (fixture.params, fixture.state_and_ledger, ref_cand),
        (ref_cand.parameter_registry, ref_cand.state_and_ledger, ref_cand.event),
        (ref_cand.parameter_registry, ref_cand.state_and_ledger, bad_seed_hist),
    )
        _assert_refused_before_placement(
            () -> Kamerton.compute_load_training(
                probe,
                fixture.cfg,
                params,
                state_ledger;
                initialization = fixture.init_rec,
                last_reset_event = reset_arg,
            ),
            probe,
            :invalid_phase_authority,
        )
    end
    return nothing
end

function _assert_invalid_step_identity_calls(owner, batch_a, batch_other, freeze)
    raw_in = Kamerton.backend_array(
        owner.backend,
        Kamerton.compute_cast(Core.BFloat16, zeros(Float32, 2, 4)),
    )
    raw_tgt = Kamerton.backend_array(
        owner.backend,
        Kamerton.compute_cast(Core.BFloat16, zeros(Float32, 2, 3)),
    )
    calls = (
        () -> Kamerton.compute_train_step!(owner, raw_in, raw_tgt, freeze),
        () -> Kamerton.compute_train_step!(
            owner,
            raw_in,
            raw_tgt,
            freeze;
            input_sha256 = batch_other.input_sha256,
            target_sha256 = batch_other.target_sha256,
        ),
        () -> Kamerton.compute_train_step!(
            owner,
            batch_a,
            freeze;
            input_sha256 = batch_a.input_sha256,
        ),
        () -> Kamerton.compute_train_step!(
            owner,
            batch_a,
            freeze;
            target_sha256 = batch_a.target_sha256,
        ),
        () -> Kamerton.compute_train_step!(
            owner,
            batch_a,
            freeze;
            input_sha256 = "zz"^32,
            target_sha256 = batch_a.target_sha256,
        ),
        () -> Kamerton.compute_train_step!(
            owner,
            batch_a,
            freeze;
            input_sha256 = batch_other.input_sha256,
            target_sha256 = batch_a.target_sha256,
        ),
    )
    for op in calls
        err = captured_test_failure(op)
        @test err isa OptimizerError && err.code === :invalid_phase_authority
    end
    return nothing
end

function _assert_invalid_run_identity_calls(owner, batch_a, batch_diff_in, freeze)
    raw_in = Kamerton.backend_array(
        owner.backend,
        Kamerton.compute_cast(Core.BFloat16, zeros(Float32, 2, 4)),
    )
    raw_tgt = Kamerton.backend_array(
        owner.backend,
        Kamerton.compute_cast(Core.BFloat16, zeros(Float32, 2, 3)),
    )
    raw_batch = (; input = raw_in, target = raw_tgt)
    forged_batch = (;
        input = raw_in,
        target = raw_tgt,
        input_sha256 = batch_diff_in.input_sha256,
        target_sha256 = batch_diff_in.target_sha256,
    )
    out_of_range_slot = Kamerton.ComputeStagedBatchSlot(
        owner.owner_id,
        999,
        batch_a.input_sha256,
        batch_a.target_sha256,
        Val(:owned),
    )
    tampered_slot = Kamerton.ComputeStagedBatchSlot(
        owner.owner_id,
        batch_a.slot_index,
        batch_diff_in.input_sha256,
        batch_a.target_sha256,
        Val(:owned),
    )
    raw_entry, _ = Kamerton._compute_resolve_staged_batch(owner, batch_a, 1)
    calls = (
        () -> Kamerton.compute_train_run!(owner, (raw_batch,), freeze; count = 1),
        () -> Kamerton.compute_train_run!(owner, (forged_batch,), freeze; count = 1),
        () -> Kamerton.compute_train_run!(owner, (raw_entry,), freeze; count = 1),
        () ->
            Kamerton.compute_train_run!(owner, (out_of_range_slot,), freeze; count = 1),
        () -> Kamerton.compute_train_run!(owner, (tampered_slot,), freeze; count = 1),
        () -> Kamerton.compute_train_run!(
            owner,
            (raw_batch,),
            freeze;
            count = 1,
            batch_identities = ((;
                input_sha256 = batch_diff_in.input_sha256,
                target_sha256 = batch_diff_in.target_sha256,
            ),),
        ),
        () -> Kamerton.compute_train_run!(
            owner,
            (batch_a,),
            freeze;
            count = 1,
            batch_identities = ((;
                input_sha256 = batch_a.input_sha256,
                target_sha256 = nothing,
            ),),
        ),
        () -> Kamerton.compute_train_run!(
            owner,
            (batch_a,),
            freeze;
            count = 1,
            batch_identities = ((;
                input_sha256 = batch_diff_in.input_sha256,
                target_sha256 = batch_a.target_sha256,
            ),),
        ),
        () ->
            Kamerton.compute_train_run!(owner, (batch_a, raw_batch), freeze; count = 1),
    )
    for op in calls
        err = captured_test_failure(op)
        @test err isa OptimizerError && err.code === :invalid_phase_authority
    end
    return nothing
end

function _ordinary_apply_reference_generation(fixture, ordinary, freeze)
    grad_reg = _train_zero_gradient_registry(fixture.params)
    grad_snap = Kamerton._snapshot_gradients(fixture.model, fixture.params, grad_reg)
    grad_sha = Kamerton._optimizer_gradient_sha256(fixture.params, grad_snap)
    req = Kamerton._native_optimizer_request(
        fixture.cfg,
        fixture.params,
        grad_reg,
        grad_sha,
        ordinary.input_sha256,
        ordinary.target_sha256,
        fixture.state_and_ledger,
        fixture.init_rec,
        freeze,
    )
    expected_gen =
        Kamerton._optimizer_apply_generation(fixture.model, fixture.opt_cfg, req, grad_snap)
    cand = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        fixture.model,
        fixture.opt_cfg,
        req,
    )
    @test cand.parameter_registry.parameter_generation_id == expected_gen
    return cand
end

function _assert_ordinary_step_generation_matches(backend, fixture, input_view, target_view)
    input_art = _train_source_artifact_payload("input", "input", input_view)
    target_art = _train_source_artifact_payload("target", "target", target_view)
    ordinary =
        Kamerton._runner_native_phase_sources(fixture.cfg, input_art, target_art).source_tensor()
    owner_v = _train_load_owner(backend, fixture)
    owner_a = _train_load_owner(backend, fixture)
    b_views = Kamerton.compute_place_training_batch(owner_v, input_view, target_view)
    b_arts = Kamerton.compute_place_training_batch(owner_a, input_art, target_art)
    @test b_views isa Kamerton.ComputeStagedBatchSlot && isimmutable(b_views)
    @test !hasproperty(b_views, :input) && !hasproperty(b_views, :target)
    @test b_views.input_sha256 == ordinary.input_sha256 == b_arts.input_sha256
    @test b_views.target_sha256 == ordinary.target_sha256 == b_arts.target_sha256

    entry_v, _ = Kamerton._compute_resolve_staged_batch(owner_v, b_views, 1)
    host_in = Kamerton.backend_to_host(backend, entry_v.input)
    host_tgt = Kamerton.backend_to_host(backend, entry_v.target)
    @test host_in isa Matrix{Core.BFloat16}
    @test _compute_representation_tensorpack_sha256("input", host_in) !=
          ordinary.input_sha256
    if fixture.cfg.workload_configuration.loss_identity === :mean_squared_error
        @test host_tgt isa Matrix{Core.BFloat16}
        @test _compute_representation_tensorpack_sha256("target", host_tgt) !=
              ordinary.target_sha256
    else
        @test host_tgt == Float32[1.0f0 0.0f0 0.0f0; 0.0f0 1.0f0 0.0f0]
        @test _compute_representation_tensorpack_sha256("target", host_tgt) !=
              ordinary.target_sha256
    end

    freeze = Kamerton.OptimizerFreezeSelection(fixture.model)
    res_v = Kamerton.compute_train_run!(owner_v, (b_views,), freeze; count = 1)
    res_a = Kamerton.compute_train_run!(owner_a, (b_arts,), freeze; count = 1)
    ord_cand = _ordinary_apply_reference_generation(fixture, ordinary, freeze)
    @test res_v.parameter_generation_id == res_a.parameter_generation_id
    @test res_v.parameter_generation_id ==
          ord_cand.parameter_registry.parameter_generation_id
    @test res_v.parameter_generation_id == ord_cand.optimizer_state.parameter_generation_id
    @test Kamerton.compute_train_dump_state(owner_v).parameter_registry.parameter_generation_id ==
          ord_cand.parameter_registry.parameter_generation_id
    return nothing
end

function _assert_staging_digest_controls(backend, mse_fix)
    (x1, t1), (x2, t2) = _train_test_source_views(:mean_squared_error)
    owner = _train_load_owner(backend, mse_fix)
    b1 = Kamerton.compute_place_training_batch(owner, x1, t1)
    b2 = Kamerton.compute_place_training_batch(owner, x2, t2)
    probe = _RefusalPlacementProbeBackend(backend)
    probe_owner = _train_load_owner(probe, mse_fix)
    for (in_id, tgt_id) in
        ((b1.input_sha256, b1.target_sha256), (b2.input_sha256, b1.target_sha256))
        _assert_refused_before_placement(
            () -> Kamerton.compute_place_training_batch(
                probe_owner,
                x2,
                t2;
                input_sha256 = in_id,
                target_sha256 = tgt_id,
            ),
            probe,
            :invalid_phase_authority,
        )
    end
    b1_checked = Kamerton.compute_place_training_batch(
        owner,
        x1,
        t1;
        input_sha256 = b1.input_sha256,
        target_sha256 = b1.target_sha256,
    )
    @test (b1_checked.input_sha256, b1_checked.target_sha256) ==
          (b1.input_sha256, b1.target_sha256)
    alt_in = _train_source_artifact_payload("input", "step_input", x1)
    alt_tgt = _train_source_artifact_payload("target", "step_target", t1)
    alt_staged = Kamerton.compute_place_training_batch(owner, alt_in, alt_tgt)
    @test alt_staged.input_sha256 == alt_in.reference.sha256 != b1.input_sha256
    @test alt_staged.target_sha256 == alt_tgt.reference.sha256 != b1.target_sha256
    return nothing
end

function _assert_ordinary_artifact_identity_and_generation_parity(backend)
    mse_fix = _train_test_fixture(:adamw32; loss_identity = :mean_squared_error, seed = 61)
    ce_fix =
        _train_test_fixture(:adamw32; loss_identity = :softmax_cross_entropy, seed = 63)
    x_non_bf16 = _train_f32_tensor_view(
        Float32[0.1f0 -0.3f0 0.7f0 -0.9f0; -0.7f0 0.1f0 -0.3f0 0.9f0],
    )
    t_mse_non_bf16 =
        _train_f32_tensor_view(Float32[0.3f0 -0.1f0 0.7f0; -0.9f0 0.3f0 -0.7f0])
    t_ce_classes = _train_u32_tensor_view(UInt32[0, 1])
    _assert_ordinary_step_generation_matches(backend, mse_fix, x_non_bf16, t_mse_non_bf16)
    _assert_ordinary_step_generation_matches(backend, ce_fix, x_non_bf16, t_ce_classes)

    mse_owner = _train_load_owner(backend, mse_fix)
    ce_owner = _train_load_owner(backend, ce_fix)
    bf16_half = Kamerton.BFloat16(UInt16(0x3f00))
    bf16_in = Kamerton._runner_canonical_tensor_view(
        Kamerton.BFloat16[bf16_half for _ = 1:8],
        (UInt64(2), UInt64(4)),
        Kamerton.BF16,
    )
    onehot_tgt = _train_f32_tensor_view(Float32[1.0f0 0.0f0 0.0f0; 0.0f0 1.0f0 0.0f0])
    bf16_err = captured_test_failure(
        () -> Kamerton.compute_place_training_batch(mse_owner, bf16_in, t_mse_non_bf16),
    )
    onehot_err = captured_test_failure(
        () -> Kamerton.compute_place_training_batch(ce_owner, x_non_bf16, onehot_tgt),
    )
    partial_err = captured_test_failure(
        () -> Kamerton.compute_place_training_batch(
            mse_owner,
            x_non_bf16,
            t_mse_non_bf16;
            input_sha256 = "11"^32,
        ),
    )
    @test bf16_err isa OperatorError && bf16_err.code === :unsupported_source_dtype
    @test onehot_err isa OperatorError && onehot_err.code === :rank_mismatch
    @test partial_err isa OptimizerError && partial_err.code === :invalid_phase_authority
    @test isempty(mse_owner._staged_batches) && isempty(ce_owner._staged_batches)
    _assert_staging_digest_controls(backend, mse_fix)
    return nothing
end

function assert_compute_train_admission_controls(backend)
    fix_a = _train_test_fixture(:adamw32; seed = 51)
    fix_b = _train_test_fixture(:adamw32; seed = 53)
    (x1, t1), (x2, t2) = _train_test_source_views(:mean_squared_error)
    freeze = Kamerton.OptimizerFreezeSelection(fix_a.model)
    owner_a = _train_load_owner(backend, fix_a)
    owner_b = _train_load_owner(backend, fix_a)
    owner_c = _train_load_owner(backend, fix_a)
    owner_same = _train_load_owner(backend, fix_a)
    owner_tv = _train_load_owner(backend, fix_a)
    batch_a = Kamerton.compute_place_training_batch(owner_a, x1, t1)
    batch_diff_in = Kamerton.compute_place_training_batch(owner_b, x2, t1)
    batch_diff_tgt = Kamerton.compute_place_training_batch(owner_c, x1, t2)
    batch_same = Kamerton.compute_place_training_batch(owner_same, x1, t1)
    @test batch_a.input_sha256 != batch_diff_in.input_sha256
    @test batch_a.target_sha256 == batch_diff_in.target_sha256
    @test batch_a.input_sha256 == batch_diff_tgt.input_sha256
    @test batch_a.target_sha256 != batch_diff_tgt.target_sha256

    res_a = Kamerton.compute_train_run!(owner_a, (batch_a,), freeze; count = 1)
    res_b = Kamerton.compute_train_run!(owner_b, (batch_diff_in,), freeze; count = 1)
    res_c = Kamerton.compute_train_run!(owner_c, (batch_diff_tgt,), freeze; count = 1)
    res_same = Kamerton.compute_train_step!(
        owner_same,
        batch_same,
        freeze;
        input_sha256 = batch_same.input_sha256,
        target_sha256 = batch_same.target_sha256,
    )
    res_tv = Kamerton.compute_train_step!(owner_tv, x1, t1, freeze)
    @test isempty(owner_tv._staged_batches)
    @test res_a.parameter_generation_id != res_b.parameter_generation_id
    @test res_a.parameter_generation_id != res_c.parameter_generation_id
    @test res_b.parameter_generation_id != res_c.parameter_generation_id
    @test res_a.parameter_generation_id == res_same.parameter_generation_id
    @test res_a.parameter_generation_id == res_tv.parameter_generation_id

    before_cursor = owner_a.step_cursor
    before_updates = owner_a.optimizer_state.update_count
    before_gen = owner_a.optimizer_state.parameter_generation_id
    before_reads = owner_a.transfer_counts.status_word_reads
    before_loss = Kamerton.compute_train_read_last_loss(owner_a)
    before_dump = Kamerton.compute_train_dump_state(owner_a)
    @test before_dump.parameter_registry.parameter_generation_id ==
          res_a.parameter_generation_id
    @test Kamerton.compute_train_dump_state(owner_b).parameter_registry.parameter_generation_id ==
          res_b.parameter_generation_id

    probe = _RefusalPlacementProbeBackend(backend)
    _assert_crossed_checkpoint_refusals(backend, probe, fix_a, fix_b, before_dump)
    _assert_init_and_ledger_refusals(probe, fix_a, fix_b)
    _assert_invalid_step_identity_calls(owner_a, batch_a, batch_diff_in, freeze)
    _assert_invalid_run_identity_calls(owner_a, batch_a, batch_diff_in, freeze)
    _assert_ordinary_artifact_identity_and_generation_parity(backend)
    _assert_compute_train_failure_controls(backend, owner_a, batch_a, freeze, fix_a)

    @test owner_a.retired == false
    @test owner_a.step_cursor == before_cursor
    @test owner_a.optimizer_state.update_count == before_updates
    @test owner_a.optimizer_state.parameter_generation_id == before_gen
    @test owner_a.transfer_counts.status_word_reads == before_reads
    @test reinterpret(UInt32, Kamerton.compute_train_read_last_loss(owner_a)) ==
          reinterpret(UInt32, before_loss)
    _assert_dumped_states_bit_exact(Kamerton.compute_train_dump_state(owner_a), before_dump)
    # Pre-flight refusals must leave the owner active for subsequent valid steps.
    after_res = Kamerton.compute_train_run!(owner_a, (batch_a,), freeze; count = 1)
    @test after_res.completed_steps == 1 && after_res.total_steps == 2
    return nothing
end
