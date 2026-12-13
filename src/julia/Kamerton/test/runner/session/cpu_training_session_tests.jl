function cpu_training_session_fixture(; corrupt_second = false)
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    supplied = train_inputs(golden; count = 3)
    if corrupt_second
        record = only(values(train_step_records(golden["logical_input"])))
        payload = train_step_payload(record)
        payload[1:4] = collect(reinterpret(UInt8, Float32[NaN32]))
        corrupted = write_tensor_pack((
            TensorRecord(
                name = record.name,
                dtype = record.dtype,
                shape = record.shape,
                payload = payload,
            ),
        ))
        supplied = Tuple(
            (name, identity, name == "step_00000001_input" ? corrupted : bytes) for
            (name, identity, bytes) in supplied
        )
    end
    request, inputs = apply_request("train", configuration, supplied, APPLY_NEXT)
    artifacts = Dict(artifact.reference.name => artifact for artifact in inputs)
    admitted = Kamerton._runner_train_step_state(configuration, artifacts)
    sources = (;
        artifacts,
        admitted,
        ordinals = Kamerton._runner_train_roles(request.inputs),
        cyclic_step_limit = nothing,
    )
    operation = Kamerton._runner_prepare_training_session(
        Kamerton._RunnerForwardExecutor(),
        request,
        configuration,
        sources,
    )
    return (; request, inputs, operation)
end

@testset "Should preserve final training bytes when one CPU session advances one owner across uneven RUNs" begin
    # Given: an ordinary three-step train request, loaded once without any publication.
    withenv(TRAIN_STEP_SOURCE...) do
        fixture = cpu_training_session_fixture()
        ordinary = Kamerton._execute_runner_request(
            Kamerton._RunnerForwardExecutor(),
            fixture.request,
            fixture.inputs,
        )
        # When: the same private starting state advances one step, then two more.
        completed = [fixture.operation.run(count) for count in (1, 2)]
        result = fixture.operation.finish()
        # Then: generations, optimizer bytes, losses and transcript equal the single invocation.
        @test completed == [1, 3]
        @test result.exit_code == ordinary.exit_code == 0
        @test result.report_bytes == ordinary.report_bytes
        @test getproperty.(result.outputs, :bytes) == getproperty.(ordinary.outputs, :bytes)
    end
end

@testset "Should refuse final state publication when a later CPU training RUN fails" begin
    # Given: a correctly authenticated nonfinite value only in the second ordinary batch.
    withenv(TRAIN_STEP_SOURCE...) do
        fixture = cpu_training_session_fixture(corrupt_second = true)
        # When: the first private prefix completes but the next fails before a complete transcript.
        first_completion = fixture.operation.run(1)
        failure = try
            fixture.operation.run(1)
            nothing
        catch error
            error
        end
        # Then: only the first prefix completed; no incomplete final-state encoder can succeed.
        @test first_completion == 1
        @test failure isa OptimizerError && failure.code === :nonfinite_update
        refused = Kamerton._runner_ordinary_failure(fixture.request, failure)
        @test refused.exit_code == 3 && isempty(refused.outputs)
        report = train_step_members(train_step_json(refused.report_bytes))
        @test train_step_members(report["error"])["reason_code"] == "non_finite"
        @test_throws Kamerton.OptimizerError fixture.operation.finish()
    end
end

isdefined(@__MODULE__, :_native_run_framed_cyclic_train) ||
    include("runner_cyclic_session_test_support.jl")

@testset "Should read loss and export the checkpoint only when a cyclic OpenBLAS session reaches FINISH" begin
    # Given: two distinct input/target pairs on the same resident owner the CPU launcher uses.
    withenv(TRAIN_STEP_SOURCE...) do
        golden = train_step_golden_cell("2a", "bf16")
        configuration = apply_configuration(golden, "2a", "bf16")
        supplied = cyclic_distinct_train_inputs(golden; step_count = 10)
        request, payloads = apply_request("train", configuration, supplied, APPLY_NEXT)
        artifacts = Dict(payload.reference.name => payload for payload in payloads)
        admitted = Kamerton._runner_train_step_state(configuration, artifacts)
        ordinals = Kamerton._runner_train_roles(request.inputs; session = true)
        owner = Kamerton._cpu_training_owner(configuration, admitted)
        Kamerton.compute_prepare_training_step!(owner, admitted.freeze)
        session = Kamerton._runner_prepare_resident_training_session(
            request,
            (; artifacts, admitted, ordinals, cyclic_step_limit = 10),
            owner,
        )
        # When: two separate RUN commands wrap the two pairs, without publishing the final loss or state.
        for completed in (2, 4)
            @test session.run(2) == completed
            @test owner.transfer_counts.loss_scalar_reads == 0
            @test owner.transfer_counts.full_payload_downloads == 0
        end
        # Then: FINISH publishes the fourth update from pair two, with one loss read and one checkpoint.
        result = session.finish()
        @test result.exit_code == 0
        @test owner.transfer_counts.loss_scalar_reads == 1
        @test owner.transfer_counts.full_payload_downloads == 1
        report = train_step_members(train_step_json(result.report_bytes))
        provenance = train_step_members(report["provenance"])
        final_step = train_step_members(only(provenance["train_steps"]))
        @test final_step["step_ordinal"] == "00000001"
        evidence = train_step_members(provenance["update_evidence"])
        @test train_step_members(evidence["after"])["update_count"] == "4"
        for role in ("input", "target")
            @test train_step_members(final_step["$(role)_artifact_identity"]) ==
                  Kamerton._runner_content_identity(
                artifacts["step_00000001_$role"].reference,
            )
        end
    end
end

function run_cpu_cyclic_session(
    configuration,
    supplied,
    declared_limit::Int,
    run_counts::Tuple;
    send_finish::Bool = true,
    stage_only_control::Bool = false,
)
    request, payloads = apply_request("train", configuration, supplied, APPLY_NEXT)
    return _native_run_framed_cyclic_train(
        Kamerton._RunnerForwardExecutor(),
        request,
        payloads,
        declared_limit,
        run_counts;
        send_finish,
        stage_only_control,
        commit = TRAIN_STEP_SOURCE[1].second,
        tree = TRAIN_STEP_SOURCE[2].second,
    )
end

const CPU_TRAIN_PUBLISHED_FILES = sort!(
    vcat([apply_file(role, identity) for (role, identity) in APPLY_NEXT], ["report.json"]),
)

@testset "Should match unrolled parity and emit single-step provenance when cyclic train session wraps and finishes early" begin
    # Given: two distinct (input, target) pairs with step_count=10 and an unrolled 4-step reference [0, 1, 0, 1].
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    cyclic_inputs = cyclic_distinct_train_inputs(golden; step_count = 10)
    by_name = Dict(name => (identity, bytes) for (name, identity, bytes) in cyclic_inputs)
    unrolled_inputs = (
        (row for row in cyclic_inputs if row[1] != "train_sequence_control")...,
        ("step_00000002_input", by_name["step_00000000_input"]...),
        ("step_00000002_target", by_name["step_00000000_target"]...),
        ("step_00000003_input", by_name["step_00000001_input"]...),
        ("step_00000003_target", by_name["step_00000001_target"]...),
    )
    unrolled = apply_execute("train", configuration, unrolled_inputs, APPLY_NEXT)
    # When: a cyclic train --session executes RUN(1) + RUN(3) = 4 wrapped steps ending on pair 00000001 (< 10).
    cyclic = run_cpu_cyclic_session(configuration, cyclic_inputs, 10, (1, 3))
    # Then: exact published file set, final state bytes, loss, generations, and pair-1 artifact identities match unrolled parity bit-for-bit.
    @test unrolled.exit_code == 0 && cyclic.exit_code == 0
    @test sort!(collect(keys(cyclic.published))) == CPU_TRAIN_PUBLISHED_FILES
    for (role, identity) in APPLY_NEXT
        file = apply_file(role, identity)
        @test cyclic.published[file] == unrolled.published[file]
    end
    cyclic_prov = train_provenance(cyclic)
    unrolled_prov = train_provenance(unrolled)
    @test train_update_side(cyclic, "before")["update_count"] == "0"
    @test train_update_side(cyclic, "after")["update_count"] == "4"
    @test length(cyclic_prov["train_steps"]) == 1
    final_cyclic = train_step_members(only(cyclic_prov["train_steps"]))
    final_unrolled = train_step_members(unrolled_prov["train_steps"][4])
    @test final_cyclic["step_ordinal"] == "00000001"
    for role in ("input", "target")
        identity_expected = train_step_members(final_unrolled["$(role)_artifact_identity"])
        actual_identity = train_step_members(final_cyclic["$(role)_artifact_identity"])
        @test actual_identity["name"] == "step_00000001_$role" &&
              actual_identity["sha256"] == identity_expected["sha256"] &&
              actual_identity["byte_count"] == identity_expected["byte_count"]
    end
    @test final_cyclic["loss"] == final_unrolled["loss"]
    @test final_cyclic["incoming_parameter_generation_id"] ==
          final_unrolled["incoming_parameter_generation_id"]
    @test final_cyclic["incoming_parameter_generation_id"] !=
          train_update_side(cyclic, "before")["parameter_generation_id"]
    @test final_cyclic["outgoing_parameter_generation_id"] ==
          train_update_side(cyclic, "after")["parameter_generation_id"]
    # And: downstream consumer adopts the published pair-1 cyclic train report directly.
    adopted = adoption_backward(
        golden,
        configuration,
        cyclic.published["next_parameters.tensorpack"];
        producer = cyclic,
    )
    @test adopted.exit_code == 0
    @test adoption_snapshot(adopted.published["report.json"])["parameter_generation_id"] ==
          train_update_side(cyclic, "after")["parameter_generation_id"]
end

@testset "Should match single-step incoming generation and refuse invalid cyclic session boundaries when executed" begin
    # Given: two distinct training pairs with step_count=10.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    cyclic_inputs = cyclic_distinct_train_inputs(golden; step_count = 10)
    # When: cyclic train finishes after exactly 1 step (1 < 10), and invalid controls are sent.
    single = run_cpu_cyclic_session(configuration, cyclic_inputs, 10, (1,))
    # Stage ONLY train_sequence_control so mismatched_open fails BEFORE any TensorPack read or state import.
    mismatched_open = run_cpu_cyclic_session(
        configuration,
        cyclic_inputs,
        9,
        (1,);
        stage_only_control = true,
    )
    zero_finish = run_cpu_cyclic_session(configuration, cyclic_inputs, 10, ())
    over_run = run_cpu_cyclic_session(configuration, cyclic_inputs, 10, (6, 5))
    non_cyclic_early =
        run_cpu_cyclic_session(configuration, cyclic_inputs[1:(end-1)], 2, (1,))
    # Then: single-step binds incoming == before and adopts cleanly; all invalid boundaries fail closed with exact messages.
    @test single.exit_code == 0
    @test sort!(collect(keys(single.published))) == CPU_TRAIN_PUBLISHED_FILES
    single_step = train_step_members(only(train_provenance(single)["train_steps"]))
    @test single_step["step_ordinal"] == "00000000"
    @test single_step["incoming_parameter_generation_id"] ==
          train_update_side(single, "before")["parameter_generation_id"]
    @test single_step["outgoing_parameter_generation_id"] ==
          train_update_side(single, "after")["parameter_generation_id"]
    @test adoption_backward(
        golden,
        configuration,
        single.published["next_parameters.tensorpack"];
        producer = single,
    ).exit_code == 0
    for (failed, expected_message) in (
        (mismatched_open, "OPEN allowance differs from the ordinary request"),
        (zero_finish, "FINISH requires a completed ordinary prefix"),
        (over_run, "session integer is outside its exact domain"),
        (non_cyclic_early, "FINISH requires a completed ordinary prefix"),
    )
        err = train_step_members(adoption_report(failed.published["report.json"])["error"])
        @test failed.exit_code == 2 &&
              collect(keys(failed.published)) == ["report.json"] &&
              occursin(expected_message, err["message"])
    end
end

function poison_cyclic_step_inputs(cyclic_inputs)
    corrupt = Dict(
        "step_00000000_input" => Vector{UInt8}(repeat("not-a-tensorpack-0", 4)),
        "step_00000001_input" => Vector{UInt8}(repeat("not-a-tensorpack-1", 4)),
    )
    return Tuple(
        (name, identity, get(corrupt, name, bytes)) for
        (name, identity, bytes) in cyclic_inputs
    )
end

@testset "Should pre-decode cyclic batches before READY and skip TensorPack parsing when a cyclic CPU RUN executes" begin
    # Given: valid cyclic batches and a poisoned copy whose step bytes carry invalid TensorPack magic.
    withenv(TRAIN_STEP_SOURCE...) do
        golden = train_step_golden_cell("2a", "bf16")
        configuration = apply_configuration(golden, "2a", "bf16")
        cyclic_inputs = cyclic_distinct_train_inputs(golden; step_count = 10)
        request, payloads = apply_request("train", configuration, cyclic_inputs, APPLY_NEXT)
        valid_artifacts = Dict(payload.reference.name => payload for payload in payloads)
        original_inputs =
            (valid_artifacts["step_00000000_input"], valid_artifacts["step_00000001_input"])
        admitted = Kamerton._runner_train_step_state(configuration, valid_artifacts)
        ordinals = Kamerton._runner_train_roles(request.inputs; session = true)
        poisoned_request, poisoned_payloads = apply_request(
            "train",
            configuration,
            poison_cyclic_step_inputs(cyclic_inputs),
            APPLY_NEXT,
        )
        poisoned_artifacts =
            Dict(payload.reference.name => payload for payload in poisoned_payloads)
        poisoned_sources =
            (; artifacts = poisoned_artifacts, admitted, ordinals, cyclic_step_limit = 10)
        # When: prepare decodes valid packs once before READY, artifacts are poisoned before RUN, and poisoned prepare/step are probed.
        operation = Kamerton._runner_prepare_training_session(
            Kamerton._RunnerForwardExecutor(),
            request,
            configuration,
            (; artifacts = valid_artifacts, admitted, ordinals, cyclic_step_limit = 10),
        )
        valid_artifacts["step_00000000_input"] = poisoned_artifacts["step_00000000_input"]
        valid_artifacts["step_00000001_input"] = poisoned_artifacts["step_00000001_input"]
        completed = [operation.run(1), operation.run(3)]
        valid_artifacts["step_00000000_input"], valid_artifacts["step_00000001_input"] =
            original_inputs
        finished = operation.finish()
        prepare_failure = captured_test_failure() do
            Kamerton._runner_prepare_training_session(
                Kamerton._RunnerForwardExecutor(),
                poisoned_request,
                configuration,
                poisoned_sources,
            )
        end
        fresh_owner = Kamerton._cpu_training_owner(configuration, admitted)
        placement_failure = captured_test_failure() do
            Kamerton.compute_place_training_batch(
                fresh_owner,
                poisoned_artifacts["step_00000000_input"],
                poisoned_artifacts["step_00000000_target"],
            )
        end
        # Then: prepare and direct placement reject corrupt packs with exact TensorPackFormatError message, while cyclic RUN skips parsing.
        @test prepare_failure isa TensorPackFormatError
        @test occursin("TensorPack magic is invalid", sprint(showerror, prepare_failure))
        @test placement_failure isa TensorPackFormatError
        @test occursin("TensorPack magic is invalid", sprint(showerror, placement_failure))
        @test completed == [1, 4]
        @test finished.exit_code == 0
        report = train_step_members(train_step_json(finished.report_bytes))
        provenance = train_step_members(report["provenance"])
        final_step = train_step_members(only(provenance["train_steps"]))
        @test train_step_members(
            train_step_members(provenance["update_evidence"])["after"],
        )["update_count"] == "4"
        @test final_step["step_ordinal"] == "00000001"
        @test isfinite(final_step["loss"])
    end
end
