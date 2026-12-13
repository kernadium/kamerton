# Shared recording-port helpers for staged reset publication and resident training
# sequencing tests across both device executors without cross-engine coupling.

mutable struct RunnerResidentRecordingOwner{Backend}
    configuration::ConfigurationRecord
    optimizer_trajectory::NamedTuple
    calls::Vector{Tuple{String,String}}
    decoded_first_inputs::Vector{Float32}
    checkpoints::Int
    loss_calls::Int
    fail_at::Int
end

function runner_resident_recording_configuration()
    model = ModelConfiguration(
        input_width = 2,
        model_width = 2,
        intermediate_width = 2,
        block_count = 1,
        output_width = 2,
        output_bias = false,
        rms_epsilon = 1.0e-5,
    )
    workload = WorkloadConfiguration(batch_size = 1, loss_identity = :mean_squared_error)
    optimizer = OptimizerConfiguration(
        optimizer_variant = :adamw32,
        variant_payload = OptimizerVariantPayload(),
        learning_rate = 0.001,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.01,
    )
    execution = ExecutionConfiguration(
        engine_id = "julia",
        backend_id = "reactant_xla",
        provider_id = "reactant_project_owned_cpu_optimizer",
        configuration_id = "native_resident_phase",
        target_id = "native",
        device_id = "cpu",
        master_dtype = :fp32,
        compute_dtype = :bf16,
        accumulation_dtype = :fp32,
        storage_dtype = :bf16,
        materialization_permission = "none",
    )
    return ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = workload,
        optimizer_configuration = optimizer,
        execution_configuration = execution,
    )
end

function runner_resident_recording_owner(
    backend;
    configuration = runner_resident_recording_configuration(),
    fail_at = 0,
)
    state = (; parameter_generation_id = ParameterGenerationId(repeat("0", 64)))
    return RunnerResidentRecordingOwner{backend}(
        configuration,
        (; current_state = state),
        Tuple{String,String}[],
        Float32[],
        0,
        0,
        fail_at,
    )
end

function Kamerton._runner_resident_step!(
    owner::RunnerResidentRecordingOwner,
    phase_sources::NamedTuple,
    freeze;
    capture_groups::Tuple = (),
    batch_identity,
    owned_runtime,
)
    @test freeze === :recorded_freeze
    @test batch_identity == Kamerton._RUNNER_TRAIN_STEP_BATCH_IDENTITY
    decoded = phase_sources.source_tensor()
    @test decoded.input isa TensorView{Float32,2}
    @test decoded.target isa TensorView{Float32,2}
    push!(owner.calls, (phase_sources.input_name, phase_sources.target_name))
    push!(owner.decoded_first_inputs, decoded.input[1, 1])
    step = length(owner.calls)
    step == owner.fail_at && throw(CapabilityRefused("recorded resident failure"))
    # Recording-only ordering control, not a native-store execution claim.
    incoming = owner.optimizer_trajectory.current_state.parameter_generation_id.value
    capture = isempty(capture_groups) ? nothing : (; incoming, groups = capture_groups)
    generation = ParameterGenerationId(repeat(string(step), 64))
    owner.optimizer_trajectory =
        (; current_state = (; parameter_generation_id = generation))
    return (; loss = Float32(step), capture)
end

Kamerton._runner_resident_loss_handle(::RunnerResidentRecordingOwner, result) = result.loss

function Kamerton._runner_resident_loss_value(owner::RunnerResidentRecordingOwner, loss)
    owner.loss_calls += 1
    return loss
end
function Kamerton._runner_resident_candidate(
    owner::RunnerResidentRecordingOwner,
    checkpoint_candidate,
)
    owner.checkpoints += 1
    return owner.optimizer_trajectory.current_state
end
Kamerton._runner_resident_step_products(
    owner::RunnerResidentRecordingOwner,
    result,
    owned_runtime,
) = (;
    candidate = Kamerton._runner_resident_candidate(owner, nothing),
    loss = result.loss,
    capture = result.capture,
)

function _assert_resident_source_and_final_checkpoint(
    owned_sources,
    owner,
    artifacts,
    ordinals,
    artifact,
)
    @testset "Should authenticate source tensors when the native consumer decodes inputs" begin
        # Given: owned payload declarations and a recording runtime.
        # When: the shared source port decodes a valid shape and rejects a foreign one.
        # Then: values agree and no execution or checkpoint occurs.
        @test isempty(owner.calls) && owner.checkpoints == 0
        @test owned_sources.owned_runtime.failure === Kamerton._runner_native_error
        @test owned_sources.owned_runtime.backward_batch_identity ==
              Kamerton._RUNNER_BACKWARD_BATCH_IDENTITY
        @test owned_sources.owned_runtime.source_tensor === Kamerton._native_phase_tensor
        valid_source = artifact(
            "input",
            write_tensor_pack((
                TensorRecord(
                    name = "input",
                    dtype = Kamerton.FP32,
                    shape = (UInt64(1),),
                    payload = UInt8[0x00, 0x00, 0x80, 0x3e],
                ),
            )),
        )
        decoded = owned_sources.owned_runtime.source_tensor(
            valid_source,
            "input",
            (UInt64(1),),
            Kamerton.FP32,
        )
        @test decoded[1] == 0.25f0
        @test_throws RunnerError owned_sources.owned_runtime.source_tensor(
            valid_source,
            "input",
            (UInt64(2),),
            Kamerton.FP32,
        )
        @test isempty(owner.calls) && owner.checkpoints == 0
    end

    @testset "Should checkpoint only the final generation when resident steps execute" begin
        # Given: two ordered input and target artifacts.
        # When: the recording adapter completes the sequence.
        # Then: generation joins, source identities and one final checkpoint agree.
        products = owned_sources.owned_training.products(owner)
        @test owner.calls == [
            ("step_00000000_input", "step_00000000_target"),
            ("step_00000001_input", "step_00000001_target"),
        ]
        @test owner.checkpoints == 1
        @test products.candidate.parameter_generation_id.value == repeat("2", 64)
        @test getindex.(products.steps, "loss") == Float32[1, 2]
        @test getindex.(products.steps, "incoming_parameter_generation_id") ==
              [repeat("0", 64), repeat("1", 64)]
        @test getindex.(products.steps, "outgoing_parameter_generation_id") ==
              [repeat("1", 64), repeat("2", 64)]
        for (row, ordinal) in zip(products.steps, ordinals), role in ("input", "target")
            @test row["$(role)_artifact_identity"] == Kamerton._runner_content_identity(
                artifacts["step_$(ordinal)_$role"].reference,
            )
        end
    end
    return nothing
end

function _assert_resident_session_runs(
    constructor,
    backend,
    configuration,
    request,
    sources,
    owner,
)
    @testset "Should retain one trajectory without checkpoints when session RUN prefixes complete" begin
        # Given: the same owned native source policy, selected for a retained session.
        retained = runner_resident_recording_owner(backend; configuration)
        session_sources = Kamerton._runner_owned_native_sources(
            constructor(identity),
            request,
            configuration,
            merge(sources, (; session_preparation = true, cyclic_step_limit = nothing)),
        )
        operation = session_sources.owned_training.products(retained)
        # When: separate RUN callbacks advance consecutive ordinary batches.
        completed = [operation.run(1), operation.run(1)]
        # Then: the adapter retains one owner and defers the only checkpoint until FINISH.
        @test operation.work_limit == 2 && !operation.allows_positive_prefix
        @test completed == [1, 2]
        @test retained.calls == owner.calls
        @test retained.optimizer_trajectory.current_state ==
              owner.optimizer_trajectory.current_state
        @test retained.checkpoints == 0
    end

    @testset "Should withhold a checkpoint when the next retained native RUN fails" begin
        # Given: one resident owner that fails on its second real step.
        retained = runner_resident_recording_owner(backend; configuration, fail_at = 2)
        session_sources = Kamerton._runner_owned_native_sources(
            constructor(identity),
            request,
            configuration,
            merge(sources, (; session_preparation = true, cyclic_step_limit = nothing)),
        )
        operation = session_sources.owned_training.products(retained)
        # When: one prefix succeeds, then the following numerical callback fails.
        @test operation.run(1) == 1
        # Then: no final state has crossed the checkpoint or publication boundary.
        @test_throws CapabilityRefused operation.run(1)
        @test retained.checkpoints == 0
    end

    @testset "Should wrap cyclic resident RUNs in O(1) memory with pre-decoded views and zero intermediate host loss readbacks when train_sequence_control is active" begin
        # Given: a cyclic resident training session with K=2 distinct pairs and work_limit=10.
        retained = runner_resident_recording_owner(backend; configuration)
        cyclic_sources = Kamerton._runner_owned_native_sources(
            constructor(identity),
            request,
            configuration,
            merge(sources, (; session_preparation = true, cyclic_step_limit = 10)),
        )
        operation = cyclic_sources.owned_training.products(retained)
        # When: two uneven RUN chunks wrap across the 2-pair cycle (2 + 3 = 5 steps < 10).
        completed = [operation.run(2), operation.run(3)]
        # Then: batches wrap [0,1,0,1,0] with pre-decoded values and zero host loss reads/checkpoints during RUN.
        @test operation.work_limit == 10 && operation.allows_positive_prefix
        @test completed == [2, 5]
        @test retained.calls == [
            ("step_00000000_input", "step_00000000_target"),
            ("step_00000001_input", "step_00000001_target"),
            ("step_00000000_input", "step_00000000_target"),
            ("step_00000001_input", "step_00000001_target"),
            ("step_00000000_input", "step_00000000_target"),
        ]
        @test retained.decoded_first_inputs == Float32[0.25, 0.75, 0.25, 0.75, 0.25]
        @test retained.loss_calls == 0 && retained.checkpoints == 0
    end
    return nothing
end

function _assert_resident_single_and_capture_rejections(backend, request, sources, artifact)
    failed = runner_resident_recording_owner(backend; fail_at = 2)
    @test_throws CapabilityRefused Kamerton._runner_resident_training_products(
        request,
        sources,
        failed,
    )
    @test failed.checkpoints == 0
    @test length(failed.calls) == 2
    single_request = parse_request(
        Kamerton._canonical_json(RunnerTestSupport.request_document(verb = "train-step")),
    )
    single_sources = (;
        admitted = sources.admitted,
        artifacts = Dict("input" => artifact("input"), "target" => artifact("target")),
    )
    single = runner_resident_recording_owner(backend)
    single_products =
        Kamerton._runner_resident_training_products(single_request, single_sources, single)
    @test single.calls == [("input", "target")]
    @test single.checkpoints == 1
    @test single_products.candidate.parameter_generation_id.value == repeat("1", 64)
    @test single_products.capture === nothing
    selected = runner_resident_recording_owner(backend)
    groups = Kamerton._RUNNER_CAPTURE_GROUPS
    selected_products = Kamerton._runner_resident_training_products(
        single_request,
        merge(single_sources, (; diagnostic_capture_groups = groups)),
        selected,
    )
    @test selected_products.capture == (; incoming = repeat("0", 64), groups)
    @test selected_products.candidate.parameter_generation_id.value == repeat("1", 64)
    @test selected.calls == [("input", "target")]
    @test selected.checkpoints == 1
    for (error_type, rejected_request, rejected_sources) in (
        (RunnerError, request, merge(sources, (; diagnostic_capture_groups = groups))),
        (
            ConfigurationError,
            single_request,
            merge(single_sources, (; diagnostic_capture_groups = ("unknown",))),
        ),
    )
        rejected = runner_resident_recording_owner(backend)
        @test_throws error_type Kamerton._runner_resident_training_products(
            rejected_request,
            rejected_sources,
            rejected,
        )
        @test isempty(rejected.calls)
        @test rejected.checkpoints == 0
    end
    return nothing
end

function _resident_pack_bytes(role::String, values::Vector{Float32})
    return write_tensor_pack((
        TensorRecord(
            name = role,
            dtype = Kamerton.FP32,
            shape = (UInt64(1), UInt64(length(values))),
            payload = collect(reinterpret(UInt8, values)),
        ),
    ))
end

function assert_resident_training_sequencing(constructor, backend::Symbol)
    # Given: explicit artifact declarations and valid authenticated TensorPack bytes.
    configuration = runner_resident_recording_configuration()
    artifact(name, bytes = _resident_pack_bytes("input", Float32[0.25, 0.5])) =
        RunnerArtifactPayload(
            RunnerOutputDeclaration(
                name,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "$name.tensorpack",
            ),
            bytes,
        )
    ordinals = ("00000000", "00000001")
    artifacts = Dict{String,RunnerArtifactPayload}(
        "step_00000000_input" => artifact(
            "step_00000000_input",
            _resident_pack_bytes("input", Float32[0.25, 0.5]),
        ),
        "step_00000000_target" => artifact(
            "step_00000000_target",
            _resident_pack_bytes("target", Float32[0.1, 0.2]),
        ),
        "step_00000001_input" => artifact(
            "step_00000001_input",
            _resident_pack_bytes("input", Float32[0.75, 0.5]),
        ),
        "step_00000001_target" => artifact(
            "step_00000001_target",
            _resident_pack_bytes("target", Float32[0.3, 0.4]),
        ),
    )
    sources = (; artifacts, admitted = (; freeze = :recorded_freeze), ordinals)
    request = parse_request(
        Kamerton._canonical_json(RunnerTestSupport.request_document(verb = "train")),
    )
    owner = runner_resident_recording_owner(backend; configuration)
    owned_sources = Kamerton._runner_owned_native_sources(
        constructor(identity),
        request,
        configuration,
        sources,
    )
    # When: the caller-owned native boundary receives the final-only sequence
    # Then: share final-only resident sequencing for the selected adapter control
    _assert_resident_source_and_final_checkpoint(
        owned_sources,
        owner,
        artifacts,
        ordinals,
        artifact,
    )
    _assert_resident_session_runs(
        constructor,
        backend,
        configuration,
        request,
        sources,
        owner,
    )
    _assert_resident_single_and_capture_rejections(backend, request, sources, artifact)
    return nothing
end
