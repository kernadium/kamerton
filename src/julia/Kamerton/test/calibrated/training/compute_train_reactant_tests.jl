# Reactant-specific single-executable compile-count, donated_args=:auto HLO aliasing,
# and CPU Q8 / forced-subnormal refusal proofs for whole-step compute_train_run!.

function _invoke_reactant_whole_step!(step_fn, backend, owner, entry, active_d)
    opt = owner.optimizer_state
    return step_fn(
        backend,
        owner.params,
        opt.moments,
        opt.first_beta_products,
        opt.second_beta_products,
        owner.run_status,
        owner.last_loss,
        entry.input,
        entry.target,
        active_d,
        opt.codebooks,
        owner.specs,
        owner.hyper,
        owner.loss_kind,
        owner.rms_epsilon,
    )
end

function _assert_reactant_cpu_q8_and_subnormal_refusals(
    backend,
    extension,
    fixture,
    active_d,
)
    q8_fixture = _train_quantized_state_fixture(43)
    q8_other = _train_quantized_state_fixture(47)
    q8_invalid_err = captured_test_failure(
        () -> Kamerton.compute_load_training(
            backend,
            q8_fixture.cfg,
            q8_fixture.params,
            q8_other.state_and_ledger;
            initialization = q8_other.init_rec,
        ),
    )
    @test q8_invalid_err isa OptimizerError &&
          q8_invalid_err.code === :parameter_generation_mismatch
    q8_load_err = captured_test_failure(
        () -> Kamerton.compute_load_training(
            backend,
            q8_fixture.cfg,
            q8_fixture.params,
            q8_fixture.state_and_ledger;
            initialization = q8_fixture.init_rec,
        ),
    )
    @test q8_load_err isa CapabilityRefused

    sub_owner = _train_load_owner(backend, fixture)
    (sub_b1, _), _ = _train_test_batches(sub_owner)
    sub_entry, _ = Kamerton._compute_resolve_staged_batch(sub_owner, sub_b1, 1)
    Base.ScopedValues.with(extension._REACTANT_SUBNORMAL_PROBE_REQUIRED => true) do
        step_fn = Kamerton.backend_compile_step(
            backend,
            Kamerton._compute_whole_step_kernel!;
            donate = true,
            sync = false,
        )
        _invoke_reactant_whole_step!(step_fn, backend, sub_owner, sub_entry, active_d)
    end
    Kamerton._compute_synchronize_train_state(sub_owner)
    word = Int64(only(Kamerton.backend_to_host(backend, sub_owner.run_status)))
    @test Kamerton._compute_decode_run_status_word(word) == (:subnormal, 0)
    _assert_dumped_states_bit_exact(
        Kamerton.compute_train_dump_state(sub_owner),
        (;
            parameter_registry = fixture.params,
            state_and_ledger = fixture.state_and_ledger,
        ),
    )
    _assert_reactant_cpu_nonfinite_precedes_subnormal(backend, extension, fixture, active_d)
    return nothing
end

function _assert_reactant_cpu_nonfinite_precedes_subnormal(
    backend,
    extension,
    fixture,
    active_d,
)
    # Planted simultaneous non-finite loss + live XLA subnormal flush:
    # target = 1e22 keeps input_gradient finite (triggering live subnormal flush -> false)
    # while MSE loss overflows to Inf32 (finite_ok -> false); exit 3 must win over exit 5.
    (x1, _), _ = _train_test_source_views(:mean_squared_error)
    overflow_tgt = _train_f32_tensor_view(Float32[1.0f22 0.0f0 0.0f0; 0.0f0 0.0f0 0.0f0])
    both_owner = _train_load_owner(backend, fixture)
    both_slot = Kamerton.compute_place_training_batch(both_owner, x1, overflow_tgt)
    both_entry, _ = Kamerton._compute_resolve_staged_batch(both_owner, both_slot, 1)
    Base.ScopedValues.with(extension._REACTANT_SUBNORMAL_PROBE_REQUIRED => true) do
        probe_fn = Kamerton.backend_compile_step(
            backend,
            Kamerton._compute_traced_loss_and_grad;
            donate = false,
            sync = true,
        )
        _, _, _, bwd_finite_ok, bwd_subnormal_ok = probe_fn(
            backend,
            both_owner.params,
            both_entry.input,
            both_entry.target,
            both_owner.loss_kind,
            both_owner.rms_epsilon,
        )
        @test !Bool(Kamerton.backend_to_host(backend, bwd_finite_ok))
        @test !Bool(Kamerton.backend_to_host(backend, bwd_subnormal_ok))
        step_fn = Kamerton.backend_compile_step(
            backend,
            Kamerton._compute_whole_step_kernel!;
            donate = true,
            sync = false,
        )
        _invoke_reactant_whole_step!(step_fn, backend, both_owner, both_entry, active_d)
    end
    Kamerton._compute_synchronize_train_state(both_owner)
    both_word = Int64(only(Kamerton.backend_to_host(backend, both_owner.run_status)))
    @test Kamerton._compute_decode_run_status_word(both_word) == (:nonfinite, 0)
    _assert_dumped_states_bit_exact(
        Kamerton.compute_train_dump_state(both_owner),
        (;
            parameter_registry = fixture.params,
            state_and_ledger = fixture.state_and_ledger,
        ),
    )
    return nothing
end

function assert_reactant_whole_step_compile_and_donation(backend, extension)
    fixture = _train_test_fixture(:adamw32; seed = 41)
    freeze = Kamerton.OptimizerFreezeSelection(fixture.model)
    owner = _train_load_owner(backend, fixture)
    batches, ids = _train_test_batches(owner)
    entry1, _ = Kamerton._compute_resolve_staged_batch(owner, batches[1], 1)
    active_d = Kamerton.backend_array(
        backend,
        Kamerton._compute_active_cohort_mask(fixture.model, freeze),
    )
    opt_state = owner.optimizer_state
    hlo = Kamerton.backend_execution_scope(backend) do
        string(
            Reactant.@code_hlo compile_options =
                extension._reactant_compute_compile_options(; donate = true, sync = false) Kamerton._compute_whole_step_kernel!(
                backend,
                owner.params,
                opt_state.moments,
                opt_state.first_beta_products,
                opt_state.second_beta_products,
                owner.run_status,
                owner.last_loss,
                entry1.input,
                entry1.target,
                active_d,
                opt_state.codebooks,
                owner.specs,
                owner.hyper,
                owner.loss_kind,
                owner.rms_epsilon,
            )
        )
    end
    @test occursin("tf.aliasing_output", hlo)

    # Cross-backend foreign slot staged on CpuBlasBackend is refused by Reactant owner.
    host_owner = _train_load_owner(Kamerton.cpu_blas_backend(), fixture)
    (host_slot, _), _ = _train_test_batches(host_owner)
    cross_err = captured_test_failure(
        () -> Kamerton.compute_train_run!(owner, (host_slot,), freeze; count = 1),
    )
    @test cross_err isa OptimizerError && cross_err.code === :invalid_phase_authority
    @test owner.transfer_counts.status_word_reads == UInt64(0)
    @test owner.retired == false

    before_cache = extension._reactant_compiled_step_cache_size()
    Kamerton.compute_train_run!(owner, batches, freeze; count = 3, batch_identities = ids)
    after_first = extension._reactant_compiled_step_cache_size()
    Kamerton.compute_train_run!(owner, batches, freeze; count = 2, batch_identities = ids)
    after_second = extension._reactant_compiled_step_cache_size()
    @test after_first - before_cache <= 1
    @test after_second == after_first
    @test owner.transfer_counts.status_word_reads == UInt64(2)
    @test owner.transfer_counts.full_payload_uploads == UInt64(1)
    @test owner.transfer_counts.full_payload_downloads == UInt64(0)

    if backend.backend_name == "cpu"
        _assert_reactant_cpu_q8_and_subnormal_refusals(
            backend,
            extension,
            fixture,
            active_d,
        )
    end
    _assert_reactant_prepare_recorded_and_prediction_compile_counts(backend, extension)
    return nothing
end

function _assert_reactant_prediction_owner_compile_and_subnormal(backend, extension)
    execution =
        declared_reactant_test_execution(_reactant_provider_id(backend.backend_name))
    pred_fix = Kamerton._runner_prediction_support_fixture(execution)
    before_pred = extension._reactant_compiled_step_cache_size()
    pred_owner = Kamerton.compute_load_prediction(
        backend,
        pred_fix.configuration,
        pred_fix.parameters,
    )
    after_pred_load = extension._reactant_compiled_step_cache_size()
    @test after_pred_load - before_pred <= 1
    for ordinal = 1:3
        out = Kamerton.compute_predict!(pred_owner, pred_fix.inputs[mod1(ordinal, 2)])
        @test Tuple(Kamerton.compute_cast(Float32, vec(Array(out)))) ==
              pred_fix.expected[mod1(ordinal, 2)]
    end
    @test extension._reactant_compiled_step_cache_size() == after_pred_load
    if backend.backend_name == "cpu"
        proto_d = Kamerton.backend_array(
            backend,
            Kamerton.compute_cast(Core.BFloat16, zeros(Float32, 1, 2)),
        )
        sub_exec =
            Base.ScopedValues.with(extension._REACTANT_SUBNORMAL_PROBE_REQUIRED => true) do
                Kamerton.backend_prepare_step(
                    backend,
                    Kamerton._compute_prediction_kernel,
                    backend,
                    pred_owner.params,
                    proto_d,
                    pred_owner.rms_epsilon,
                )
            end
        sub_owner = Kamerton.ComputePredictionOwner{
            typeof(backend),
            Core.BFloat16,
            typeof(pred_owner.params),
            Nothing,
            typeof(sub_exec),
        }(
            backend,
            pred_owner.configuration,
            pred_owner.workload,
            pred_owner.params,
            nothing,
            sub_exec,
            pred_owner.rms_epsilon,
            UInt64(0),
            ReentrantLock(),
        )
        sub_err = captured_test_failure(
            () -> Kamerton.compute_predict!(sub_owner, pred_fix.inputs[1]),
        )
        @test sub_err isa CapabilityRefused &&
              sub_err.message == "reactant_subnormal_semantics_unavailable"
        @test sub_owner.completed_count == UInt64(0)
    end
    return nothing
end

function _assert_reactant_prepare_recorded_and_prediction_compile_counts(backend, extension)
    prep_fix = _train_test_fixture(:adamw32; seed = 73)
    freeze = Kamerton.OptimizerFreezeSelection(prep_fix.model)
    prep_owner = _train_load_owner(backend, prep_fix)
    before_prep = extension._reactant_compiled_step_cache_size()
    Kamerton.compute_prepare_training_step!(prep_owner, freeze)
    after_prep = extension._reactant_compiled_step_cache_size()
    @test after_prep - before_prep <= 1
    prep_batches, prep_ids = _train_test_batches(prep_owner)
    Kamerton.compute_train_run!(
        prep_owner,
        prep_batches,
        freeze;
        count = 2,
        batch_identities = prep_ids,
    )
    @test extension._reactant_compiled_step_cache_size() == after_prep

    rec_owner = _train_load_owner(backend, prep_fix)
    rec_batches, rec_ids = _train_test_batches(rec_owner)
    before_rec = extension._reactant_compiled_step_cache_size()
    rec_res = Kamerton.compute_train_run!(
        rec_owner,
        rec_batches,
        freeze;
        count = 4,
        batch_identities = rec_ids,
        record_step_losses = true,
    )
    after_rec = extension._reactant_compiled_step_cache_size()
    @test after_rec - before_rec <= 1
    @test length(rec_res.step_records) == 4
    @test rec_owner.transfer_counts.status_word_reads == UInt64(1)
    @test rec_owner.transfer_counts.loss_scalar_reads == UInt64(1)
    _assert_reactant_prediction_owner_compile_and_subnormal(backend, extension)
    return nothing
end

function _reactant_capture_train_step_parity_failures(captured, plain)
    core, failures = Kamerton, Set{Symbol}()
    write_tensor_pack(captured.backward_records) ==
    write_tensor_pack(plain.backward_records) || push!(failures, :backward)
    write_tensor_pack(captured.gradient_records) ==
    write_tensor_pack(plain.gradient_records) || push!(failures, :gradients)
    all(
        _train_f32_bits(core.parameter_values(a)) ==
        _train_f32_bits(core.parameter_values(b)) for (a, b) in
        zip(captured.candidate.parameter_registry, plain.candidate.parameter_registry)
    ) || push!(failures, :parameters)
    sa, sb = captured.candidate.state_and_ledger.optimizer_state,
    plain.candidate.state_and_ledger.optimizer_state
    all(
        _train_f32_bits(core.binary32_values(a.first_moment)) ==
        _train_f32_bits(core.binary32_values(b.first_moment)) &&
            _train_f32_bits(core.binary32_values(a.second_moment)) ==
            _train_f32_bits(core.binary32_values(b.second_moment)) for
        (a, b) in zip(sa.parameter_states, sb.parameter_states)
    ) || push!(failures, :moments)
    return failures
end

function _assert_reactant_capture_train_step_parity(fixture, ts_p, ts_q)
    core = Kamerton
    @test write_tensor_pack((ts_p.output,)) == write_tensor_pack((ts_q.output,))
    @test ts_p.candidate.parameter_registry.parameter_generation_id ==
          ts_q.candidate.parameter_registry.parameter_generation_id
    sa, sb = ts_p.candidate.state_and_ledger.optimizer_state,
    ts_q.candidate.state_and_ledger.optimizer_state
    s0 = fixture.state.optimizer_state
    @test sa.optimizer_variant === sb.optimizer_variant
    @test sa.parameter_generation_id == sb.parameter_generation_id
    @test sa.cohort_ages.update_count == sb.cohort_ages.update_count == UInt64(1)
    @test _train_f32_bits(core._cohort_products(sa.cohort_ages)[1]) ==
          _train_f32_bits(core._cohort_products(sb.cohort_ages)[1])
    @test _train_f32_bits(core._cohort_products(sa.cohort_ages)[2]) ==
          _train_f32_bits(core._cohort_products(sb.cohort_ages)[2])
    @test ts_p.candidate.state_and_ledger.neuron_reset_generation_ledger ==
          ts_q.candidate.state_and_ledger.neuron_reset_generation_ledger
    @test [r.name for r in ts_p.gradient_records] == [r.name for r in ts_q.gradient_records]
    @test all(
        any(core.parameter_values(a) .!= core.parameter_values(b)) for
        (a, b) in zip(ts_p.candidate.parameter_registry, fixture.parameters)
    )
    @test all(
        any(
            core.binary32_values(a.first_moment) .!= core.binary32_values(b.first_moment),
        ) && any(
            core.binary32_values(a.second_moment) .!= core.binary32_values(b.second_moment),
        ) for (a, b) in zip(sa.parameter_states, s0.parameter_states)
    )
    @test isempty(_reactant_capture_train_step_parity_failures(ts_p, ts_q))

    # Capture-only derivative perturbation must fail gradients, parameters, and moments
    # even when forward output and parameter_generation_id lineage remain bit-identical.
    cfg, views = fixture.configuration, Dict{String,TensorView}()
    pert_recs = map(enumerate(ts_p.gradient_records)) do (idx, rec)
        vals = copy(core._float32_values(rec.payload_storage))
        idx == 1 &&
            (vals[1] = vals[1] >= 0.0f0 ? -(vals[1] + 1.0f-1) : (-vals[1] + 1.0f-1))
        views[rec.name] = canonical_tensor_view(vals, rec.shape)
        core._engine_tensor_record(rec.name, views[rec.name])
    end
    psha(n, v) =
        bytes2hex(core.sha256(write_tensor_pack((core._engine_tensor_record(n, v),))))
    pert_cand = core._compute_apply_candidate(
        core.cpu_blas_backend(),
        cfg,
        fixture.parameters,
        core.GradientRegistry(fixture.parameters, views, Val(:owned)),
        psha("input", fixture.input),
        psha("target", fixture.target),
        fixture.state,
        fixture.initialization,
        core.OptimizerFreezeSelection(cfg.model_configuration),
    )
    @test pert_cand.parameter_registry.parameter_generation_id ==
          ts_q.candidate.parameter_registry.parameter_generation_id
    pert = merge(ts_p, (; gradient_records = Tuple(pert_recs), candidate = pert_cand))
    @test write_tensor_pack((pert.output,)) == write_tensor_pack((ts_q.output,))
    failed = _reactant_capture_train_step_parity_failures(pert, ts_q)
    @test :gradients in failed && :parameters in failed && :moments in failed
    state_only = _reactant_capture_train_step_parity_failures(
        merge(ts_q, (; candidate = pert_cand)),
        ts_q,
    )
    @test :parameters in state_only && :moments in state_only
    return nothing
end

function _assert_reactant_capture_loss_case(
    executor,
    execution::ExecutionConfiguration,
    loss_identity::Symbol,
)
    fixture = _reactant_capture_fixture(execution, loss_identity)
    cfg = fixture.configuration
    cfg_doc = Kamerton._parse_json(serialize_configuration(cfg))
    all_groups = Kamerton._RUNNER_CAPTURE_GROUPS
    sub_groups = ("output_gradient", "per_sample_losses")
    rows = _reactant_capture_rows(fixture, all_groups)
    bwd_p, sub_p, cbwd_p, ts_p, ts_q = withenv(_SHIPPING_SOURCE_ENV...) do
        b, s, c = _reactant_capture_bwd_and_cache(
            executor,
            fixture,
            rows,
            cfg_doc,
            all_groups,
            sub_groups,
        )
        t1, t2 =
            _reactant_capture_train_step(executor, fixture, rows, cfg_doc, all_groups)
        (b, s, c, t1, t2)
    end
    gen = fixture.parameters.parameter_generation_id.value
    bwd_id = Kamerton._RUNNER_BACKWARD_BATCH_IDENTITY
    ts_id = Kamerton._RUNNER_TRAIN_STEP_BATCH_IDENTITY
    dec_bwd, dec_sub, dec_cbwd, dec_ts = map(
        row -> _reactant_capture_decode_check(cfg, row[1], row[2], gen, row[3]),
        (
            (bwd_p.diagnostic_capture_bytes, bwd_id, all_groups),
            (sub_p.diagnostic_capture_bytes, bwd_id, sub_groups),
            (cbwd_p.diagnostic_capture_bytes, "ordinary_forward", all_groups),
            (ts_p.diagnostic_capture_bytes, ts_id, all_groups),
        ),
    )
    @test length(dec_bwd.records) == 7 && length(dec_sub.records) == 2
    @test dec_cbwd.metadata["cache_integrity_digest"] ==
          dec_bwd.metadata["cache_integrity_digest"]
    @test dec_ts.metadata["cache_integrity_digest"] ==
          dec_bwd.metadata["cache_integrity_digest"]
    @test write_tensor_pack(dec_cbwd.records) == write_tensor_pack(dec_bwd.records)
    @test write_tensor_pack(dec_ts.records) == write_tensor_pack(dec_bwd.records)
    _assert_reactant_capture_train_step_parity(fixture, ts_p, ts_q)
    row_vals = Kamerton._float32_values(
        only(r for r in dec_bwd.records if r.name == "per_sample_loss").payload_storage,
    )
    scalar_loss = only(
        Kamerton._float32_values(
            only(r for r in bwd_p.backward_records if r.name == "loss").payload_storage,
        ),
    )
    @test sum(row_vals) / Float32(length(row_vals)) === scalar_loss
    return fixture
end

function assert_reactant_unified_diagnostic_capture(
    executor,
    extension,
    execution::ExecutionConfiguration,
)
    mse = _assert_reactant_capture_loss_case(executor, execution, :mean_squared_error)
    _assert_reactant_capture_loss_case(executor, execution, :softmax_cross_entropy)
    _assert_reactant_capture_negative_controls(extension, mse)
    return nothing
end
