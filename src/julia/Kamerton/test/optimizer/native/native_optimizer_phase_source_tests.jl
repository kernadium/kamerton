@testset "Should retain original class-index targets when native cross entropy prepares an update" begin
    # Given: a current loss workload and an authenticated UInt32 target TensorPack.
    source, parameters, state, initialization, input, _ = native_phase_fixture()
    record = configuration_identity_replace(
        source;
        workload = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = :softmax_cross_entropy,
        ),
    )
    payload = write_tensor_pack((
        TensorRecord(
            name = "class_index",
            dtype = Kamerton.UINT32,
            shape = (UInt64(1),),
            payload = UInt8[1, 0, 0, 0],
        ),
    ))
    target = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "target",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "class_index.tensorpack",
        ),
        payload,
    )
    wrong = native_phase_artifact(Float32[1], (UInt64(1),); role = "target")

    # When: wrong target dtype refuses before consumption and the valid original source is retried.
    @test_throws RunnerError cpu_phase_backward(record, parameters, input, wrong)
    phase = cpu_phase_backward(record, parameters, input, target)
    candidate = cpu_phase_apply(
        phase,
        state,
        initialization,
        OptimizerFreezeSelection(record.model_configuration),
    )

    # Then: target authority remains its original TensorPack and the complete native update succeeds.
    @test phase.target.reference.sha256 == bytes2hex(sha256(payload))
    @test candidate.parameter_registry.parameter_generation_id !=
          parameters.parameter_generation_id
    @test candidate.state_and_ledger.optimizer_state.cohort_ages.update_count == UInt64(1)
end

@testset "Should preserve native phase identity when transport wrappers and composition differ" begin
    # Given: real current configuration, initialization lineage, and original TensorPack sources.
    record, parameters, state, initialization, input, target = native_phase_fixture()
    freeze = OptimizerFreezeSelection(record.model_configuration)
    phase = cpu_phase_backward(record, parameters, input, target)

    # When: explicit phase composition and monolithic native composition use the same original bytes.
    isolated = cpu_phase_apply(phase, state, initialization, freeze)
    imported = Kamerton._runner_selftest_apply_candidate(
        Kamerton._RunnerForwardExecutor(),
        record;
        parameters,
        gradients = phase.gradients,
        input_sha256 = input.reference.sha256,
        target_sha256 = target.reference.sha256,
        state,
        initialization,
        freeze,
    )
    wrapped_input = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "step_00000000_input",
            input.reference.contract_id,
            input.reference.media_type,
            "other/input.tensorpack",
        ),
        Vector{UInt8}(codeunits(input.bytes)),
    )
    wrapped_target = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "step_00000000_target",
            target.reference.contract_id,
            target.reference.media_type,
            "other/target.tensorpack",
        ),
        Vector{UInt8}(codeunits(target.bytes)),
    )
    composed = cpu_resident_update(
        record,
        parameters,
        state,
        initialization,
        wrapped_input,
        wrapped_target,
        freeze,
    )
    left_parameters, left_state = native_phase_dump(record, isolated)
    right_parameters, right_state = native_phase_dump(record, composed)
    imported_parameters, imported_state = native_phase_dump(record, imported)

    # Then: all candidate members agree exactly, without claiming isolated process-wire parity.
    replay_bytes =
        write_tensor_pack(Kamerton._engine_state_records(composed.parameter_registry))
    @test replay_bytes isa Vector{UInt8}
    @test left_parameters.bytes isa Vector{UInt8}
    @test replay_bytes == left_parameters.bytes
    @test left_parameters.bytes == right_parameters.bytes
    @test left_parameters.bytes == imported_parameters.bytes
    @test left_state.state_tensorpack_storage == imported_state.state_tensorpack_storage
    @test left_parameters.artifact.parameter_generation_id ==
          right_parameters.artifact.parameter_generation_id
    @test left_state.descriptor_storage == right_state.descriptor_storage
    @test left_state.state_tensorpack_storage == right_state.state_tensorpack_storage
    @test left_state.neuron_reset_generation_ledger_storage ==
          right_state.neuron_reset_generation_ledger_storage
    @test isolated.parameter_registry.parameter_generation_id !=
          parameters.parameter_generation_id
    @test isolated.parameter_registry.parameter_generation_id !=
          Kamerton._parameter_generation_id(isolated.parameter_registry.entries)
    @test_throws MethodError OptimizerStepRequest(
        parameters,
        phase.gradients,
        state.optimizer_state,
        freeze,
    )
end

@testset "Should advance $variant transaction generation when every cohort is frozen" for variant in
                                                                                          (
    :adamw32,
    :hybrid_blockwise_adamw8bit,
)
    # Given: a real native graph update with nonzero moments and aged cohort products.
    record, parameters, state, initialization, input, target =
        native_phase_fixture(; variant, wide = variant === :hybrid_blockwise_adamw8bit)
    model = record.model_configuration
    active = OptimizerFreezeSelection(model)
    warm = cpu_resident_update(
        record,
        parameters,
        state,
        initialization,
        input,
        target,
        active,
    )
    prior = warm.state_and_ledger.optimizer_state
    freeze = OptimizerFreezeSelection(
        model,
        Tuple(UInt64(0):(Kamerton._optimizer_cohort_count(model)-1)),
    )
    phase = cpu_phase_backward(record, warm.parameter_registry, input, target)
    before_parameters, before_state = native_phase_dump(record, warm)

    # When: an all-frozen candidate is prepared twice and the committed result starts the next transaction.
    # Then: frozen-store preservation and stale-gradient refusal retain their own controls.
    candidate = cpu_phase_apply(phase, warm.state_and_ledger, initialization, freeze)
    replay = cpu_phase_apply(phase, warm.state_and_ledger, initialization, freeze)
    next = cpu_resident_update(
        record,
        candidate.parameter_registry,
        candidate.state_and_ledger,
        initialization,
        input,
        target,
        freeze,
    )
    ages = candidate.state_and_ledger.optimizer_state.cohort_ages

    @testset "Should advance only transaction authority when all optimizer cohorts are frozen" begin
        # Given: the frozen candidate, exact replay and next transaction.
        # When: numerical storage and generation receipts are compared.
        # Then: frozen storage is exact while transaction authority advances.
        @test native_phase_parameter_bytes(candidate.parameter_registry) ==
              native_phase_parameter_bytes(warm.parameter_registry)
        @test native_phase_moment_bytes(candidate.state_and_ledger.optimizer_state) ==
              native_phase_moment_bytes(prior)
        @test ages.first_beta_product_storage ==
              prior.cohort_ages.first_beta_product_storage
        @test ages.second_beta_product_storage ==
              prior.cohort_ages.second_beta_product_storage
        @test ages.update_count == prior.cohort_ages.update_count + UInt64(1)
        @test candidate.parameter_registry.parameter_generation_id !=
              warm.parameter_registry.parameter_generation_id
        @test candidate.parameter_registry.parameter_generation_id ==
              replay.parameter_registry.parameter_generation_id
        @test next.parameter_registry.parameter_generation_id !=
              candidate.parameter_registry.parameter_generation_id
        @test next.state_and_ledger.neuron_reset_generation_ledger ==
              state.neuron_reset_generation_ledger
        @test native_phase_dump(record, warm)[1].bytes == before_parameters.bytes
        @test native_phase_dump(record, warm)[2].descriptor_storage ==
              before_state.descriptor_storage

    end
    @testset "Should refuse stale source authority when equal bytes belong to the committed generation" begin
        # Given: pre-update gradients and a byte-identical but later committed generation.
        # When: those gradients are borrowed against the committed generation.
        stale = captured_test_failure(
            () -> Kamerton.compute_apply_optimizer_step(
                Kamerton.cpu_blas_backend(),
                model,
                record.optimizer_configuration,
                OptimizerStepRequest(
                    candidate.parameter_registry,
                    phase.gradients,
                    candidate.state_and_ledger.optimizer_state,
                    freeze,
                    Kamerton._OptimizerOnlyContext(),
                ),
            ),
        )

        # Then: semantic freshness, not numerical equality, refuses the stale source.
        @test stale isa OptimizerError
        @test stale.code === :parameter_generation_mismatch
    end
end

@testset "Should bind original TensorPack content before BF16 execution conversion when given two distinct original inputs with identical BF16 compute values" begin
    # Given: two distinct original inputs with identical BF16 compute values.
    record, parameters, state, initialization, input, target =
        native_phase_fixture(bf16 = true)
    other =
        native_phase_artifact(Float32[nextfloat(0.25f0), 0.25f0], (UInt64(1), UInt64(2)))
    left = cpu_phase_backward(record, parameters, input, target)
    right = cpu_phase_backward(record, parameters, other, target)
    other_target = native_phase_artifact(
        Float32[nextfloat(0.1f0), -0.2f0],
        (UInt64(1), UInt64(2));
        role = "target",
    )
    target_phase = cpu_phase_backward(record, parameters, input, other_target)
    freeze = OptimizerFreezeSelection(
        record.model_configuration,
        Tuple(UInt64(0):(Kamerton._optimizer_cohort_count(record.model_configuration)-1)),
    )

    # When: exact native graph phases prepare otherwise identical all-frozen transactions.
    first = cpu_phase_apply(left, state, initialization, freeze)
    second = cpu_phase_apply(right, state, initialization, freeze)
    changed_target = cpu_phase_apply(target_phase, state, initialization, freeze)

    # Then: gradient/numerical equality cannot erase original-source identity.
    @test input.reference.sha256 != other.reference.sha256
    @test left.gradient_sha256 == right.gradient_sha256
    @test native_phase_parameter_bytes(first.parameter_registry) ==
          native_phase_parameter_bytes(second.parameter_registry)
    @test first.parameter_registry.parameter_generation_id !=
          second.parameter_registry.parameter_generation_id
    @test target.reference.sha256 != other_target.reference.sha256
    @test left.gradient_sha256 == target_phase.gradient_sha256
    @test first.parameter_registry.parameter_generation_id !=
          changed_target.parameter_registry.parameter_generation_id
end
