# Named mutation rows separate fixture construction from each executed behavior.
const BACKWARD_REQUEST_MUTATIONS = (
    ("prediction-workload", fixture -> runner_backward_fixture(loss = nothing)),
    ("missing-target", fixture -> runner_backward_fixture(inputs = fixture[4][1:2])),
    (
        "unknown-input-role",
        fixture -> runner_backward_fixture(
            inputs = (
                fixture[4]...,
                native_phase_artifact(
                    Float32[0, 0],
                    (UInt64(1), UInt64(2));
                    role = "extra",
                ),
            ),
        ),
    ),
    (
        "unknown-output-role",
        fixture -> runner_backward_fixture(
            outputs = (
                backward_declaration("backward_output", "out/backward_output.tensorpack"),
                backward_declaration(
                    "gradient_snapshot",
                    "out/gradient_snapshot.tensorpack",
                ),
                backward_declaration("extra", "out/extra.tensorpack"),
            ),
        ),
    ),
    (
        "missing-gradient-snapshot",
        fixture -> runner_backward_fixture(
            outputs = (
                backward_declaration("backward_output", "out/backward_output.tensorpack"),
            ),
        ),
    ),
    (
        "protocol-contract-parameters",
        fixture -> runner_backward_fixture(
            inputs = (
                RunnerArtifactPayload(
                    backward_declaration(
                        "parameters",
                        "parameters.json",
                        BACKWARD_PROTOCOL_JSON,
                    ),
                    Vector{UInt8}(codeunits(fixture[4][1].bytes)),
                ),
                fixture[4][2:3]...,
            ),
        ),
    ),
    (
        "reset-event-without-report",
        fixture -> runner_backward_fixture(
            inputs = (fixture[4]..., backward_protocol_input("last_reset_event")),
        ),
    ),
    (
        "unpaired-capture-output",
        fixture -> runner_backward_fixture(
            outputs = (
                backward_declaration("backward_output", "out/backward_output.tensorpack"),
                backward_declaration(
                    "gradient_snapshot",
                    "out/gradient_snapshot.tensorpack",
                ),
                backward_declaration(
                    "diagnostic_capture",
                    "out/diagnostic_capture.tensorpack",
                ),
            ),
        ),
    ),
)

@testset "Should refuse a malformed backward request [$case_id] before numerical work when given one closed malformed-request mutation of an otherwise valid graph-only backward" for (
        case_id,
        mutate,
    ) in BACKWARD_REQUEST_MUTATIONS
    # Given: one closed malformed-request mutation of an otherwise valid graph-only backward.
    request, _, _, inputs = mutate(runner_backward_fixture())

    # When: the host route admits it.
    result = runner_backward_execute(request, inputs)

    # Then: usage/configuration exit 2 is reported and no output is published.
    @test result.exit_code == 2 && isempty(result.outputs)
    @test backward_members(backward_report(result)["error"])["reason_code"] ==
          "invalid_configuration"
end

@testset "Should classify an unusable backward source [$case_id] with its exit class when given a valid request whose one source is replaced by an authenticated but unusable artifact" for (
    case_id,
    loss,
    replacement,
    expected_exit,
    expected_reason,
) in (
    (
        "non-finite-input",
        :mean_squared_error,
        native_phase_artifact(Float32[Inf, 0.25], (UInt64(1), UInt64(2))),
        3,
        "non_finite",
    ),
    (
        "wrong-input-shape",
        :mean_squared_error,
        native_phase_artifact(Float32[0.25], (UInt64(1), UInt64(1))),
        2,
        "invalid_backward_value",
    ),
    (
        "class-out-of-range",
        :softmax_cross_entropy,
        RunnerArtifactPayload(
            backward_declaration("target", "target.tensorpack"),
            write_tensor_pack((
                TensorRecord(
                    name = "target",
                    dtype = Kamerton.UINT32,
                    shape = (UInt64(1),),
                    payload = UInt8[2, 0, 0, 0],
                ),
            )),
        ),
        2,
        "invalid_backward_value",
    ),
)
    # Given: a valid request whose one source is replaced by an authenticated but unusable artifact.
    _, _, _, base_inputs = runner_backward_fixture(; loss)
    inputs = map(
        artifact ->
            artifact.reference.name == replacement.reference.name ? replacement : artifact,
        base_inputs,
    )
    request, _, _, _ = runner_backward_fixture(; loss, inputs)

    # When: the host route executes it.
    result = runner_backward_execute(request, inputs)

    # Then: the exact typed failure class is reported and nothing numerical is published.
    @test result.exit_code == expected_exit && isempty(result.outputs)
    @test backward_members(backward_report(result)["error"])["reason_code"] ==
          expected_reason
end

@testset "Should fail without outputs when orchestration source identity is [$case_id]" for (
    case_id,
    environment,
) in (
    ("absent", backward_source_environment(nothing, nothing)),
    (
        "uppercase-commit",
        backward_source_environment(
            uppercase(BACKWARD_SOURCE_COMMIT),
            BACKWARD_SOURCE_TREE,
        ),
    ),
    (
        "short-tree",
        backward_source_environment(BACKWARD_SOURCE_COMMIT, BACKWARD_SOURCE_TREE[1:39]),
    ),
    ("all-zero-commit", backward_source_environment("0"^40, BACKWARD_SOURCE_TREE)),
)
    # Given: a valid backward without a lawful required tree or optional public commit claim.
    request, _, _, inputs = runner_backward_fixture()

    # When: the host route executes it.
    result = runner_backward_execute(request, inputs; environment)

    # Then: the snapshot cannot be bound, so the operation fails report-first with no output.
    @test result.exit_code == 1 && isempty(result.outputs)
    error = backward_members(backward_report(result)["error"])
    @test error["reason_code"] == "backward_execution_failed"
    @test occursin(
        "snapshot requires a consumed source tree and optional public commit claim",
        error["message"],
    )
end
