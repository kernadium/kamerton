@testset "Should reproduce OpenBLAS backward artifacts when a fresh process runs the public command" begin
    # Given: a BF16 cross-entropy request with authenticated parameter, input and class-index tensors.
    request, _, _, inputs =
        runner_backward_fixture(loss = :softmax_cross_entropy, bf16 = true)

    # When: the executable opens exactly those files, and the in-process runner uses the same BLAS setting.
    run = run_fresh_host_runner_case(
        "backward",
        request,
        inputs,
        (item, sources, _) -> runner_backward_execute(item, sources);
        env = backward_source_environment(),
    )

    # Then: the report, input gradient, loss and parameter gradients agree byte for byte.
    @test run.process.exit_code == 0
    @test isempty(run.process.stdout) && isempty(run.process.stderr)
    @test run.expected.exit_code == 0
    @test String(run.actual["report.json"]) == run.expected.report_bytes
    @test Set(keys(run.actual)) == Set(
        [
            "report.json";
            [basename(output.reference.path) for output in run.expected.outputs]
        ],
    )
    for output in run.expected.outputs
        @test String(run.actual[basename(output.reference.path)]) == output.bytes
    end
end
