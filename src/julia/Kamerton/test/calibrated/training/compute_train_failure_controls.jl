# Failure-path, configuration-mismatch, Q8-precedence, subnormal-precedence,
# and owner-retirement controls for compute_load_training and compute_train_run!.

abstract type _DelegatingTrainTestBackend <: Kamerton.AbstractComputeBackend end

Kamerton.backend_capabilities(b::_DelegatingTrainTestBackend) =
    Kamerton.backend_capabilities(b.inner)
Kamerton.backend_array(b::_DelegatingTrainTestBackend, values::AbstractArray) =
    Kamerton.backend_array(b.inner, values)
Kamerton.backend_to_host(b::_DelegatingTrainTestBackend, values::AbstractArray) =
    Kamerton.backend_to_host(b.inner, values)
Kamerton.backend_to_host(b::_DelegatingTrainTestBackend, value::Number) =
    Kamerton.backend_to_host(b.inner, value)
Kamerton.backend_execution_scope(op::Function, b::_DelegatingTrainTestBackend) =
    Kamerton.backend_execution_scope(op, b.inner)
Kamerton.backend_synchronize(b::_DelegatingTrainTestBackend, value) =
    Kamerton.backend_synchronize(b.inner, value)

function Kamerton.backend_compile_step(
    b::_DelegatingTrainTestBackend,
    step_fn;
    donate::Bool = false,
    sync::Bool = true,
)
    compiled = Kamerton.backend_compile_step(b.inner, step_fn; donate, sync)
    return (args...) -> compiled(map(a -> a === b ? b.inner : a, args)...)
end

struct _ThrowingSyncTrainBackend{B<:Kamerton.AbstractComputeBackend} <:
       _DelegatingTrainTestBackend
    inner::B
    armed::Base.RefValue{Bool}
end

function Kamerton.backend_synchronize(b::_ThrowingSyncTrainBackend, value)
    Kamerton.backend_synchronize(b.inner, value)
    b.armed[] && error("injected sync failure")
    return nothing
end

struct _SubnormalFailingHostBackend <: _DelegatingTrainTestBackend
    inner::Kamerton.CpuBlasBackend
end

Kamerton.backend_compile_step(::_SubnormalFailingHostBackend, step_fn; kwargs...) = step_fn

function Kamerton._compute_traced_loss_and_grad(
    b::_SubnormalFailingHostBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    loss, gx, gp, finite_ok, _ = Kamerton._compute_traced_loss_and_grad(
        b.inner,
        params,
        input,
        target,
        loss_kind,
        rms_epsilon,
    )
    return loss, gx, gp, finite_ok, false
end

struct _Q8UnsupportedProbeBackend{B<:Kamerton.AbstractComputeBackend} <:
       _DelegatingTrainTestBackend
    inner::B
    placements::Base.RefValue{Int}
end

_Q8UnsupportedProbeBackend(inner::B) where {B<:Kamerton.AbstractComputeBackend} =
    _Q8UnsupportedProbeBackend{B}(inner, Ref(0))

function Kamerton.backend_capabilities(b::_Q8UnsupportedProbeBackend)
    caps = Kamerton.backend_capabilities(b.inner)
    return merge(
        caps,
        (; blockwise_q8_supported = false, blockwise_q8_refusal = "probe_q8_unavailable"),
    )
end

function Kamerton.backend_array(b::_Q8UnsupportedProbeBackend, values::AbstractArray)
    b.placements[] += 1
    return Kamerton.backend_array(b.inner, values)
end

function _assert_crossed_checkpoint_refusals(backend, probe, fix_a, fix_b, step1_dump)
    _assert_refused_before_placement(
        () -> Kamerton.compute_load_training(
            probe,
            fix_a.cfg,
            fix_a.params,
            fix_b.state_and_ledger;
            initialization = fix_b.init_rec,
        ),
        probe,
        :parameter_generation_mismatch,
    )
    _assert_refused_before_placement(
        () -> Kamerton.compute_load_training(
            probe,
            fix_a.cfg,
            fix_a.params,
            step1_dump.state_and_ledger;
            initialization = fix_a.init_rec,
        ),
        probe,
        :parameter_generation_mismatch,
    )
    _assert_refused_before_placement(
        () -> Kamerton.compute_place_optimizer_state(
            probe,
            fix_a.model,
            fix_a.opt_cfg,
            fix_a.params.parameter_generation_id,
            fix_b.state_and_ledger.optimizer_state,
            fix_b.state_and_ledger.neuron_reset_generation_ledger,
        ),
        probe,
        :parameter_generation_mismatch,
    )
    return nothing
end

function _assert_init_and_ledger_refusals(probe, fix_a, fix_b)
    crossed_ledger = Kamerton.OptimizerStateAndLedger(
        fix_a.state_and_ledger.optimizer_state,
        fix_b.state_and_ledger.neuron_reset_generation_ledger,
    )
    _assert_refused_before_placement(
        () -> Kamerton.compute_load_training(
            probe,
            fix_a.cfg,
            fix_a.params,
            crossed_ledger;
            initialization = fix_a.init_rec,
        ),
        probe,
        :invalid_phase_authority,
    )
    graph_only_init = test_initialization_record(fix_a.model; seed = 51)
    graph_only_ledger = Kamerton.OptimizerStateAndLedger(
        fix_a.state_and_ledger.optimizer_state,
        Kamerton.NeuronResetGenerationLedger(graph_only_init.sha256),
    )
    wrong_model = Kamerton.ModelConfiguration(;
        input_width = UInt64(4),
        model_width = UInt64(4),
        intermediate_width = UInt64(8),
        output_width = UInt64(3),
        block_count = UInt64(2),
        output_bias = true,
        rms_epsilon = 1.0f-5,
    )
    wrong_model_init =
        test_initialization_record(wrong_model; seed = 51, optimizer = fix_a.opt_cfg)
    wrong_model_ledger = Kamerton.OptimizerStateAndLedger(
        fix_a.state_and_ledger.optimizer_state,
        Kamerton.NeuronResetGenerationLedger(wrong_model_init.sha256),
    )
    for (state_ledger, bad_init) in
        ((fix_a.state_and_ledger, nothing), (graph_only_ledger, graph_only_init))
        _assert_refused_before_placement(
            () -> Kamerton.compute_load_training(
                probe,
                fix_a.cfg,
                fix_a.params,
                state_ledger;
                initialization = bad_init,
            ),
            probe,
            :invalid_phase_authority,
        )
    end
    before_wrong_model = probe.placements[]
    wrong_model_err = captured_test_failure(
        () -> Kamerton.compute_load_training(
            probe,
            fix_a.cfg,
            fix_a.params,
            wrong_model_ledger;
            initialization = wrong_model_init,
        ),
    )
    @test wrong_model_err isa ConfigurationError
    @test probe.placements[] == before_wrong_model
    _assert_refused_before_placement(
        () -> Kamerton.compute_load_training(
            probe,
            fix_a.cfg,
            fix_a.params,
            fix_a.state_and_ledger,
        ),
        probe,
        :invalid_phase_authority,
    )
    return nothing
end

function _train_fp32_configuration(base::Kamerton.ConfigurationRecord)
    return Kamerton.ConfigurationRecord(;
        contract_id = base.contract_id,
        model_configuration = base.model_configuration,
        workload_configuration = base.workload_configuration,
        optimizer_configuration = base.optimizer_configuration,
        execution_configuration = cpu_blas_test_execution(
            "compute_train_fp32_test";
            compute_dtype = :fp32,
        ),
    )
end

function _assert_batch_configuration_mismatch_refusals(
    backend,
    owner_bf16,
    batch_bf16,
    freeze,
    fix_bf16,
)
    fp32_cfg = _train_fp32_configuration(fix_bf16.cfg)
    owner_fp32 = Kamerton.compute_load_training(
        backend,
        fp32_cfg,
        fix_bf16.params,
        fix_bf16.state_and_ledger;
        initialization = fix_bf16.init_rec,
    )
    (x1, t1), _ = _train_test_source_views(:mean_squared_error)
    batch_fp32 = Kamerton.compute_place_training_batch(owner_fp32, x1, t1)

    ce_fix =
        _train_test_fixture(:adamw32; loss_identity = :softmax_cross_entropy, seed = 67)
    owner_ce = _train_load_owner(backend, ce_fix)
    (x_ce, t_ce), _ = _train_test_source_views(:softmax_cross_entropy)
    batch_ce = Kamerton.compute_place_training_batch(owner_ce, x_ce, t_ce)

    # Wrong-shape / wrong-loss staging onto owner_bf16 is rejected before placement.
    slots_before = length(owner_bf16._staged_batches)
    bs1_err = captured_test_failure(
        () -> Kamerton.compute_place_training_batch(
            owner_bf16,
            _train_f32_tensor_view(Float32[0.5f0 -0.25f0 0.75f0 -0.5f0]),
            _train_f32_tensor_view(Float32[0.25f0 -0.5f0 0.125f0]),
        ),
    )
    @test bs1_err isa OperatorError && bs1_err.code === :dimension_mismatch
    @test length(owner_bf16._staged_batches) == slots_before

    # Foreign-owner / cross-configuration handles are refused before any device work.
    for (owner, foreign_slot) in
        ((owner_fp32, batch_bf16), (owner_bf16, batch_fp32), (owner_bf16, batch_ce))
        reads_before = owner.transfer_counts.status_word_reads
        err = captured_test_failure(
            () ->
                Kamerton.compute_train_run!(owner, (foreign_slot,), freeze; count = 1),
        )
        @test err isa OptimizerError && err.code === :invalid_phase_authority
        @test owner.transfer_counts.status_word_reads == reads_before
        @test owner.retired == false
    end

    # Internal configuration-mismatch guard also refuses cross-dtype / cross-loss entries.
    entry_bf16, _ = Kamerton._compute_resolve_staged_batch(owner_bf16, batch_bf16, 1)
    entry_ce, _ = Kamerton._compute_resolve_staged_batch(owner_ce, batch_ce, 1)
    for (cfg, entry) in ((fp32_cfg, entry_bf16), (fix_bf16.cfg, entry_ce))
        cfg_err = captured_test_failure(
            () -> Kamerton._compute_validate_batch_against_configuration(cfg, entry, 1),
        )
        @test cfg_err isa OptimizerError && cfg_err.code === :configuration_mismatch
    end
    return nothing
end

function _assert_post_staging_mutation_and_foreign_owner_controls(backend, fix_a, freeze)
    in_buf = Float32[0.5f0, -0.25f0, 0.75f0, -0.5f0, -0.5f0, 0.25f0, -0.125f0, 0.5f0]
    tgt_buf = Float32[0.25f0, -0.5f0, 0.125f0, -0.125f0, 0.75f0, -0.25f0]
    x_view = Kamerton._runner_canonical_tensor_view(
        in_buf,
        (UInt64(2), UInt64(4)),
        Kamerton.FP32,
    )
    t_view = Kamerton._runner_canonical_tensor_view(
        tgt_buf,
        (UInt64(2), UInt64(3)),
        Kamerton.FP32,
    )

    owner_ref = _train_load_owner(backend, fix_a)
    slot_ref = Kamerton.compute_place_training_batch(owner_ref, x_view, t_view)
    @test slot_ref isa Kamerton.ComputeStagedBatchSlot && isimmutable(slot_ref)
    @test propertynames(slot_ref) == (:owner_id, :slot_index, :input_sha256, :target_sha256)
    @test !hasproperty(slot_ref, :input) && !hasproperty(slot_ref, :target)
    ctor_err = captured_test_failure(
        () -> Kamerton.ComputeStagedBatchSlot(
            owner_ref.owner_id,
            1,
            slot_ref.input_sha256,
            slot_ref.target_sha256,
        ),
    )
    @test ctor_err isa MethodError

    # Mutating caller-owned source buffers after staging must not alter staged execution.
    owner_mut = _train_load_owner(backend, fix_a)
    slot_mut = Kamerton.compute_place_training_batch(owner_mut, x_view, t_view)
    fill!(in_buf, 99.0f0)
    fill!(tgt_buf, -77.0f0)
    res_ref = Kamerton.compute_train_step!(owner_ref, slot_ref, freeze)
    res_mut = Kamerton.compute_train_step!(owner_mut, slot_mut, freeze)
    @test res_mut.parameter_generation_id == res_ref.parameter_generation_id
    @test reinterpret(UInt32, Kamerton.compute_train_read_last_loss(owner_mut)) ==
          reinterpret(UInt32, Kamerton.compute_train_read_last_loss(owner_ref))
    _assert_dumped_states_bit_exact(
        Kamerton.compute_train_dump_state(owner_mut),
        Kamerton.compute_train_dump_state(owner_ref),
    )

    # Foreign owner on same backend AND foreign owner on distinct backend wrapper are refused.
    other_same = _train_load_owner(backend, fix_a)
    other_backend = _train_load_owner(_ThrowingSyncTrainBackend(backend, Ref(false)), fix_a)
    for foreign_owner in (other_same, other_backend)
        for op in (
            () ->
                Kamerton.compute_train_run!(foreign_owner, (slot_ref,), freeze; count = 1),
            () -> Kamerton.compute_train_step!(foreign_owner, slot_ref, freeze),
        )
            err = captured_test_failure(op)
            @test err isa OptimizerError && err.code === :invalid_phase_authority
        end
        @test foreign_owner.transfer_counts.status_word_reads == UInt64(0)
        @test foreign_owner.retired == false
    end
    return nothing
end

function _assert_q8_validation_before_capability_refusal(backend)
    q8_a = _train_quantized_state_fixture(71)
    q8_b = _train_quantized_state_fixture(73)
    probe = _Q8UnsupportedProbeBackend(backend)
    device_requests = Ref(0)
    function select_probe(configuration)
        device_requests[] += 1
        return probe
    end
    _assert_refused_before_placement(
        () -> Kamerton._compute_load_training_on(
            select_probe,
            q8_a.cfg,
            q8_a.params,
            q8_b.state_and_ledger;
            initialization = q8_b.init_rec,
        ),
        probe,
        :parameter_generation_mismatch,
    )
    @test device_requests[] == 0
    _assert_refused_before_placement(
        () -> Kamerton.compute_load_training(
            probe,
            q8_a.cfg,
            q8_a.params,
            q8_a.state_and_ledger,
        ),
        probe,
        :invalid_phase_authority,
    )
    _assert_refused_before_placement(
        () -> Kamerton.compute_place_optimizer_state(
            probe,
            q8_a.model,
            q8_a.opt_cfg,
            q8_a.params.parameter_generation_id,
            q8_b.state_and_ledger.optimizer_state,
            q8_b.state_and_ledger.neuron_reset_generation_ledger,
        ),
        probe,
        :parameter_generation_mismatch,
    )
    grad_reg = _train_zero_gradient_registry(q8_a.params)
    bad_step_req = Kamerton.OptimizerStepRequest(
        q8_a.params,
        grad_reg,
        q8_b.state_and_ledger.optimizer_state,
        Kamerton.OptimizerFreezeSelection(q8_a.model),
        Kamerton._OptimizerOnlyContext(),
    )
    _assert_refused_before_placement(
        () -> Kamerton.compute_apply_optimizer_step(
            probe,
            q8_a.model,
            q8_a.opt_cfg,
            bad_step_req,
        ),
        probe,
        :parameter_generation_mismatch,
    )
    before = probe.placements[]
    cap_err = captured_test_failure(
        () -> Kamerton._compute_load_training_on(
            select_probe,
            q8_a.cfg,
            q8_a.params,
            q8_a.state_and_ledger;
            initialization = q8_a.init_rec,
        ),
    )
    @test cap_err isa CapabilityRefused && cap_err.message == "probe_q8_unavailable"
    @test device_requests[] == 1
    @test probe.placements[] == before
    _assert_small_hybrid_needs_no_codec(probe, before)
    return nothing
end

function _assert_small_hybrid_needs_no_codec(probe, placements_before)
    # The hybrid optimizer stores no q8 bytes in this small model. It needs no codec.
    small = _train_test_fixture(:hybrid_blockwise_adamw8bit)
    @test all(small.state_and_ledger.optimizer_state.parameter_states) do row
        row.first_moment isa Kamerton.Binary32MomentStorage &&
            row.second_moment isa Kamerton.Binary32MomentStorage
    end
    owner = _train_load_owner(probe, small)
    @test owner.optimizer_state.update_count == 0 && probe.placements[] > placements_before
    return nothing
end

function _assert_sync_exception_retires_owner(backend, freeze, fix_a)
    throwing = _ThrowingSyncTrainBackend(backend, Ref(false))
    owner = _train_load_owner(throwing, fix_a)
    (slot, _), _ = _train_test_batches(owner)
    throwing.armed[] = true
    err = captured_test_failure(
        () -> Kamerton.compute_train_run!(owner, (slot,), freeze; count = 1),
    )
    @test err isa ErrorException && occursin("injected sync failure", err.msg)
    throwing.armed[] = false
    _assert_owner_retired(owner, slot, freeze, fix_a)
    return nothing
end

function _assert_host_nonfinite_precedes_subnormal(fix_a, freeze)
    sub_backend = _SubnormalFailingHostBackend(Kamerton.cpu_blas_backend())

    sub_owner = _train_load_owner(sub_backend, fix_a)
    (good_sub, _), _ = _train_test_batches(sub_owner)
    sub_err = captured_test_failure(
        () -> Kamerton.compute_train_run!(sub_owner, (good_sub,), freeze; count = 1),
    )
    @test sub_err isa CapabilityRefused
    _assert_owner_retired(sub_owner, good_sub, freeze, fix_a)

    both_owner = _train_load_owner(sub_backend, fix_a)
    (good_both, _), _ = _train_test_batches(both_owner)
    nan_both, _ = _train_planted_nonfinite_batches(both_owner)
    both_err = captured_test_failure(
        () -> Kamerton.compute_train_run!(both_owner, (nan_both,), freeze; count = 1),
    )
    @test both_err isa OptimizerError && both_err.code === :nonfinite_update
    _assert_owner_retired(both_owner, good_both, freeze, fix_a)
    return nothing
end

function _assert_compute_train_failure_controls(backend, owner_a, batch_a, freeze, fix_a)
    _assert_batch_configuration_mismatch_refusals(backend, owner_a, batch_a, freeze, fix_a)
    _assert_post_staging_mutation_and_foreign_owner_controls(backend, fix_a, freeze)
    _assert_q8_validation_before_capability_refusal(backend)
    _assert_sync_exception_retires_owner(backend, freeze, fix_a)
    if backend isa Kamerton.CpuBlasBackend
        _assert_host_nonfinite_precedes_subnormal(fix_a, freeze)
    end
    return nothing
end
