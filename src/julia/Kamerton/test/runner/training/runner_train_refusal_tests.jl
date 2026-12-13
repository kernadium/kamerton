@testset "Should reject invalid train roles when the ordinary sequence is incomplete or malformed" begin
    # Given: a valid initial state and two batches; each row changes only one admission condition.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    original = train_inputs(golden)
    for case_id in (
        "empty",
        "gap",
        "missing-target",
        "short-ordinal",
        "unknown-role",
        "extra-output",
        "wrong-media",
    )
        @testset "Should refuse train [$case_id] when its role grammar is invalid" begin
            # Given: a single invalid train role or final output declaration.
            inputs = if case_id == "empty"
                Tuple(row for row in original if !startswith(row[1], "step_"))
            elseif case_id == "missing-target"
                Tuple(row for row in original if row[1] != "step_00000001_target")
            elseif case_id in ("gap", "short-ordinal")
                replacement = case_id == "gap" ? "step_00000002_" : "step_1_"
                Tuple(
                    (replace(name, "step_00000001_" => replacement), identity, bytes)
                    for (name, identity, bytes) in original
                )
            elseif case_id == "unknown-role"
                (original..., ("extra", APPLY_JSON, UInt8[0x7b, 0x7d]))
            elseif case_id == "wrong-media"
                Tuple(
                    (name, name == "step_00000001_input" ? APPLY_JSON : identity, bytes) for (name, identity, bytes) in original
                )
            else
                original
            end
            outputs =
                case_id == "extra-output" ? (APPLY_NEXT..., ("output", TRAIN_STEP_PACK)) :
                APPLY_NEXT
            # When: the ordinary file path admits the request.
            observed = apply_execute("train", configuration, inputs, outputs)
            # Then: it publishes no partial state and rejects as request/configuration, not capability.
            @test observed.exit_code == 2 &&
                  collect(keys(observed.published)) == ["report.json"]
            @test isempty(train_provenance(observed)["train_steps"])
        end
    end
    # When: two input references repeat a role, the common request decoder rejects it before dispatch.
    # Then: duplicate role admission cannot bypass the train cardinality checks.
    @test_throws RunnerError apply_request(
        "train",
        configuration,
        (original..., last(original)),
        APPLY_NEXT,
    )
end

train_plain(value) =
    value isa Kamerton._JsonObject ?
    Dict{String,Any}(key => train_plain(member) for (key, member) in value.members) :
    value isa Vector ? Any[train_plain(member) for member in value] : value

"""Mutation that plants `value` in one field of one published train step."""
train_step_field_mutation(step_index, field, value) =
    document -> (document["provenance"]["train_steps"][step_index][field] = value)

@testset "Should authenticate every train transition when a later consumer adopts its report" begin
    # Given: a valid successful two-step train producer and independently rewritten canonical reports.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    producer = apply_execute("train", configuration, train_inputs(golden), APPLY_NEXT)
    # When: ordinary apply consumes the producer-bound snapshot
    # Then: authenticate every train transition when a later consumer adopts its report
    @test producer.exit_code == 0
    original = producer.published["report.json"]
    mutations = (
        ("missing-step", document -> pop!(document["provenance"]["train_steps"])),
        ("duplicate-ordinal", train_step_field_mutation(2, "step_ordinal", "00000000")),
        (
            "broken-first-generation",
            train_step_field_mutation(1, "incoming_parameter_generation_id", "ab"^32),
        ),
        (
            "broken-middle-generation",
            train_step_field_mutation(2, "incoming_parameter_generation_id", "ab"^32),
        ),
        (
            "broken-final-generation",
            train_step_field_mutation(2, "outgoing_parameter_generation_id", "ab"^32),
        ),
        ("boolean-loss", train_step_field_mutation(1, "loss", true)),
        ("non-fp32-loss", train_step_field_mutation(1, "loss", 0.1)),
        (
            "wrong-input-identity",
            document -> (
                document["provenance"]["train_steps"][1]["input_artifact_identity"]["sha256"] =
                    "ab"^32
            ),
        ),
        (
            "wrong-target-role",
            document -> (
                document["provenance"]["train_steps"][2]["target_artifact_identity"]["name"] = "target"
            ),
        ),
        ("unknown-inline-field", train_step_field_mutation(1, "extra", nothing)),
        (
            "wrong-count-delta",
            document -> (
                document["provenance"]["update_evidence"]["after"]["update_count"] = "1"
            ),
        ),
        (
            "count-overflow",
            document -> (
                document["provenance"]["update_evidence"]["before"]["update_count"] = "18446744073709551615"
            ),
        ),
        ("unknown-train-input", document -> (document["inputs"][end]["name"] = "extra")),
        ("non-train-producer", document -> (document["verb"] = "train-step")),
    )
    for (case_id, mutate!) in mutations
        @testset "Should refuse train producer [$case_id] when its inline chain is not authentic" begin
            # Given: one planted defect in the closed producer evidence.
            document = train_plain(train_step_json(original))
            mutate!(document)
            bytes = Vector{UInt8}(Kamerton._canonical_json(document))
            @test bytes != original
            changed = (; published = Dict("report.json" => bytes))
            # When: backward attempts to adopt the purported final generation.
            observed = adoption_backward(
                golden,
                configuration,
                producer.published["next_parameters.tensorpack"];
                producer = changed,
            )
            # Then: malformed provenance is exit 4, never graph-only fallback or partial gradient publication.
            @test observed.exit_code == 4 &&
                  collect(keys(observed.published)) == ["report.json"]
            @test train_step_members(
                adoption_report(observed.published["report.json"])["error"],
            )["reason_code"] == "invalid_backward_artifact"
        end
    end
end

@testset "Should retain report-only failure when candidate Reactant train reaches its native port" begin
    # Given: the exact candidate route and an injected failure at the authenticated native port.
    golden = train_step_golden_cell("2a", "bf16")
    configuration =
        last(train_step_golden_request(golden, "2a", "bf16"; backend = :reactant))
    calls = Ref(0)
    executor = KamertonReactantHost._RunnerReactantExecutor(
        (_, _, _) ->
            (calls[] += 1; throw(CapabilityRefused("test_native_port_unavailable"))),
    )
    # When: ordinary train admits the route.
    observed =
        apply_execute("train", configuration, train_inputs(golden), APPLY_NEXT; executor)
    # Then: there is no GPU execution, host fallback, or false capability refusal.
    @test observed.exit_code == 1 &&
          calls[] == 1 &&
          collect(keys(observed.published)) == ["report.json"]
    error = train_step_members(adoption_report(observed.published["report.json"])["error"])
    @test error["reason_code"] == "train_execution_failed"
    @test occursin("test_native_port_unavailable", error["message"])
end

@testset "Should refuse train_sequence_control in one-shot train and train-step when outside ordinary sessions" begin
    # Given: a valid cyclic train control artifact supplied to one-shot train and train-step.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    cyclic_inputs = cyclic_distinct_train_inputs(golden; step_count = 5)
    # When: one-shot train and one-shot train-step admit those inputs without --session.
    one_shot_train = apply_execute("train", configuration, cyclic_inputs, APPLY_NEXT)
    control_row = last(cyclic_inputs)
    step_request, step_sources, step_cfg = train_step_golden_request(
        golden,
        "2a",
        "bf16";
        extra_inputs = (
            RunnerArtifactPayload(
                RunnerOutputDeclaration(
                    control_row[1],
                    control_row[2]...,
                    "train_sequence_control.json",
                ),
                control_row[3],
            ),
        ),
    )
    one_shot_step = mktempdir() do dir
        train_step_run(step_request, step_sources, dir)
    end
    # Then: both refuse with exit 2, exact diagnostic messages, and publish only their failure report.
    train_err = train_step_members(
        adoption_report(one_shot_train.published["report.json"])["error"],
    )
    step_err =
        train_step_members(adoption_report(one_shot_step.published["report.json"])["error"])
    @test one_shot_train.exit_code == 2 &&
          collect(keys(one_shot_train.published)) == ["report.json"] &&
          occursin(
              "train_sequence_control is permitted only in ordinary --session train",
              train_err["message"],
          )
    @test one_shot_step.exit_code == 2 &&
          collect(keys(one_shot_step.published)) == ["report.json"] &&
          occursin("train-step input role is unknown", step_err["message"])
    @test step_cfg == configuration
end

@testset "Should admit inclusive cyclic bounds and refuse repeated pairs or duplicate control when session roles validate" begin
    # Given: two distinct pairs at boundary step counts, repeated pairs, and a duplicate control role.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    low_req, low_payloads = apply_request(
        "train",
        configuration,
        cyclic_distinct_train_inputs(golden; step_count = 2),
        APPLY_NEXT,
    )
    high_req, high_payloads = apply_request(
        "train",
        configuration,
        cyclic_distinct_train_inputs(golden; step_count = 2147483647),
        APPLY_NEXT,
    )
    repeated = (
        train_inputs(golden; count = 2)...,
        ("train_sequence_control", APPLY_JSON, cyclic_train_control_bytes(4)),
    )
    repeated_request, _ = apply_request("train", configuration, repeated, APPLY_NEXT)
    duplicate_control_refs = (low_req.inputs..., last(low_req.inputs))
    # When: session role admission and control decoding inspect inclusive bounds, repeated pairs, and duplicate control.
    low_roles = Kamerton._runner_train_roles(low_req.inputs; session = true)
    low_count = Kamerton._runner_train_sequence_count(low_req, last(low_payloads))
    high_count = Kamerton._runner_train_sequence_count(high_req, last(high_payloads))
    repeated_failure = try
        Kamerton._runner_train_roles(repeated_request.inputs; session = true)
        nothing
    catch error
        error
    end
    duplicate_failure = try
        Kamerton._runner_train_roles(duplicate_control_refs; session = true)
        nothing
    catch error
        error
    end
    # Then: K and 2^31-1 are admitted while repeated pairs and duplicate control roles fail with exact messages.
    @test low_roles == ("00000000", "00000001") &&
          low_count == 2 &&
          high_count == 2147483647
    @test repeated_failure isa ConfigurationError && occursin(
        "cyclic train sequence requires distinct (input, target) pair identities",
        repeated_failure.message,
    )
    @test duplicate_failure isa ConfigurationError &&
          occursin("train input role occurs twice", duplicate_failure.message)
end

@testset "Should refuse cyclic train control [$case_id] when closed JSON contract fails" for (
    case_id,
    pair_count,
    raw_bytes,
    expected_error,
    expected_message,
) in (
    (
        "below-K",
        2,
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":1}",
        ConfigurationError,
        "train control requires canonical schema and integer K <= N <= 2147483647",
    ),
    (
        "above-max",
        2,
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":2147483648}",
        ConfigurationError,
        "train control requires canonical schema and integer K <= N <= 2147483647",
    ),
    (
        "boolean-true-k1",
        1,
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":true}",
        ConfigurationError,
        "train control requires canonical schema and integer K <= N <= 2147483647",
    ),
    (
        "boolean-false-k1",
        1,
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":false}",
        ConfigurationError,
        "train control requires canonical schema and integer K <= N <= 2147483647",
    ),
    (
        "fraction",
        2,
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":2.5}",
        ConfigurationError,
        "train control requires canonical schema and integer K <= N <= 2147483647",
    ),
    (
        "noncanonical",
        2,
        "{\"step_count\":4,\"schema\":\"kamerton.train-sequence-control/v1\"}",
        ConfigurationError,
        "train control requires canonical schema and integer K <= N <= 2147483647",
    ),
    (
        "duplicate-key",
        2,
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":4,\"step_count\":4}",
        ConfigurationError,
        "duplicate configuration field: step_count",
    ),
    (
        "extra-field",
        2,
        "{\"extra\":0,\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":4}",
        RunnerError,
        "train control fields are incomplete or unknown",
    ),
    (
        "wrong-schema",
        2,
        "{\"schema\":\"kamerton.train-sequence-control/v2\",\"step_count\":4}",
        ConfigurationError,
        "train control requires canonical schema and integer K <= N <= 2147483647",
    ),
)
    # Given: one invalid control payload alongside K valid distinct training pairs (including K=1 for Bool).
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    supplied =
        pair_count == 1 ?
        (
            train_inputs(golden; count = 1)...,
            ("train_sequence_control", APPLY_JSON, cyclic_train_control_bytes(1)),
        ) : cyclic_distinct_train_inputs(golden; step_count = 4)
    request, payloads = apply_request("train", configuration, supplied, APPLY_NEXT)
    base_decl = last(payloads).reference
    mutated = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            base_decl.name,
            base_decl.contract_id,
            base_decl.media_type,
            base_decl.path,
        ),
        Vector{UInt8}(codeunits(raw_bytes)),
    )
    # When: canonical cyclic train control validation inspects the authenticated bytes.
    failure = try
        Kamerton._runner_train_sequence_count(request, mutated)
        nothing
    catch error
        error
    end
    # Then: each malformed or out-of-range control fails closed with its exact typed message.
    @test failure isa expected_error
    @test occursin(expected_message, failure.message)
end

@testset "Should fail cyclic train control and OPEN limit mismatch before opening numerical packs when invalid" begin
    # Given: only the control file staged on disk with zero numerical TensorPack files present.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    bad_request, bad_payloads = apply_request(
        "train",
        configuration,
        cyclic_distinct_train_inputs(golden; step_count = 1),
        APPLY_NEXT,
    )
    valid_request, valid_payloads = apply_request(
        "train",
        configuration,
        cyclic_distinct_train_inputs(golden; step_count = 10),
        APPLY_NEXT,
    )
    # When: session input reading validates train_sequence_control and OPEN session_limit ahead of TensorPacks.
    bad_failure, mismatch_failure = mktempdir() do directory
        write(joinpath(directory, last(bad_payloads).reference.path), last(bad_payloads).bytes)
        first_err = try
            Kamerton._runner_forward_read_inputs(
                bad_request,
                configuration,
                directory;
                session_limit = 1,
            )
            nothing
        catch error
            error
        end
        write(
            joinpath(directory, last(valid_payloads).reference.path),
            last(valid_payloads).bytes,
        )
        second_err = try
            Kamerton._runner_forward_read_inputs(
                valid_request,
                configuration,
                directory;
                session_limit = 9,
            )
            nothing
        catch error
            error
        end
        first_err, second_err
    end
    # Then: both control-bound and OPEN-mismatch errors win before any absent numerical file is opened.
    @test bad_failure isa ConfigurationError && occursin(
        "train control requires canonical schema and integer K <= N <= 2147483647",
        bad_failure.message,
    )
    @test mismatch_failure isa RunnerError &&
          mismatch_failure.code === :invalid_request &&
          occursin(
              "OPEN allowance differs from the ordinary request",
              mismatch_failure.message,
          )
end
