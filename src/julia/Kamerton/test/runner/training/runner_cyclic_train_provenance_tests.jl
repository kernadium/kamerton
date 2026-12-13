function build_cyclic_producer_report(
    producer_bytes,
    control_row;
    executed::Int = 3,
    mutate! = _ -> nothing,
)
    doc = train_plain(train_step_json(producer_bytes))
    push!(
        doc["inputs"],
        Dict{String,Any}(
            "name" => "train_sequence_control",
            "contract_id" => control_row[2][1],
            "media_type" => control_row[2][2],
            "path" => "train_sequence_control.json",
            "byte_count" => string(length(control_row[3])),
            "sha256" => train_step_sha(control_row[3]),
        ),
    )
    doc["provenance"]["update_evidence"]["after"]["update_count"] = string(executed)
    last_step = deepcopy(doc["provenance"]["train_steps"][2])
    ordinal = lpad(string((executed - 1) % 2), 8, '0')
    last_step["step_ordinal"] = ordinal
    for role in ("input", "target")
        matched =
            only(item for item in doc["inputs"] if item["name"] == "step_$(ordinal)_$role")
        last_step["$(role)_artifact_identity"] = Dict{String,Any}(
            "name" => matched["name"],
            "contract_id" => matched["contract_id"],
            "media_type" => matched["media_type"],
            "byte_count" => matched["byte_count"],
            "sha256" => matched["sha256"],
        )
    end
    if executed == 1
        last_step["incoming_parameter_generation_id"] =
            doc["provenance"]["update_evidence"]["before"]["parameter_generation_id"]
    end
    doc["provenance"]["train_steps"] = Any[last_step]
    mutate!(doc)
    return (;
        published = Dict("report.json" => Vector{UInt8}(Kamerton._canonical_json(doc)))
    )
end

@testset "Should refuse tampered cyclic train producer reports when downstream adoption verifies single-step provenance" begin
    # Given: a valid two-step train report transformed into cyclic single-step producer reports with planted mutations.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    base_inputs = cyclic_distinct_train_inputs(golden; step_count = 5)
    producer = apply_execute("train", configuration, base_inputs[1:(end-1)], APPLY_NEXT)
    @test producer.exit_code == 0
    control_row = last(base_inputs)
    mutations = (
        (
            "two-step-rows",
            3,
            "the train step count differs from its input pairs",
            doc -> push!(
                doc["provenance"]["train_steps"],
                deepcopy(doc["provenance"]["train_steps"][1]),
            ),
        ),
        (
            "wrong-ordinal",
            3,
            "cyclic train step_ordinal disagrees with executed update_count delta",
            doc -> (doc["provenance"]["train_steps"][1]["step_ordinal"] = "00000001"),
        ),
        (
            "executed-gt1-unchanged-incoming",
            3,
            "cyclic train incoming generation disagrees with executed step count",
            doc -> (
                doc["provenance"]["train_steps"][1]["incoming_parameter_generation_id"] =
                    doc["provenance"]["update_evidence"]["before"]["parameter_generation_id"]
            ),
        ),
        (
            "executed-1-mismatched-incoming",
            1,
            "cyclic train incoming generation disagrees with executed step count",
            doc -> (
                doc["provenance"]["train_steps"][1]["incoming_parameter_generation_id"] =
                    "cd"^32
            ),
        ),
        (
            "outgoing-not-after",
            3,
            "cyclic train step generation transition is invalid",
            doc -> (
                doc["provenance"]["train_steps"][1]["outgoing_parameter_generation_id"] =
                    "ab"^32
            ),
        ),
        (
            "outgoing-equals-incoming",
            3,
            "cyclic train step generation transition is invalid",
            doc -> (
                doc["provenance"]["train_steps"][1]["incoming_parameter_generation_id"] =
                    doc["provenance"]["train_steps"][1]["outgoing_parameter_generation_id"]
            ),
        ),
        (
            "non-advancing-count",
            3,
            "cyclic train update_count must advance",
            doc ->
                (doc["provenance"]["update_evidence"]["after"]["update_count"] = "0"),
        ),
        (
            "excessive-step-delta",
            3,
            "cyclic train executed step count is out of bounds",
            doc -> (
                doc["provenance"]["update_evidence"]["after"]["update_count"] = "2147483648"
            ),
        ),
    )
    # When: downstream backward validates valid and mutated cyclic single-step reports.
    valid_three = adoption_backward(
        golden,
        configuration,
        producer.published["next_parameters.tensorpack"];
        producer = build_cyclic_producer_report(
            producer.published["report.json"],
            control_row;
            executed = 3,
        ),
    )
    refusals = [
        (
            case_id,
            expected_message,
            adoption_backward(
                golden,
                configuration,
                producer.published["next_parameters.tensorpack"];
                producer = build_cyclic_producer_report(
                    producer.published["report.json"],
                    control_row;
                    executed,
                    mutate!,
                ),
            ),
        ) for (case_id, executed, expected_message, mutate!) in mutations
    ]
    # Then: valid cyclic single-step provenance adopts cleanly while every planted defect fails with exit 4 and its exact message.
    @test valid_three.exit_code == 0
    for (_, expected_message, observed) in refusals
        err =
            train_step_members(adoption_report(observed.published["report.json"])["error"])
        @test observed.exit_code == 4 &&
              collect(keys(observed.published)) == ["report.json"] &&
              occursin(expected_message, err["message"])
    end
end
