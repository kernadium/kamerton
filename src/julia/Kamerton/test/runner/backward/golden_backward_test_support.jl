"""Case 1a: ordinary BF16 backward, with no activation cache from a forward pass."""
function golden_backward_fixture(execution)
    golden = authenticated_golden_case_bytes(
        "1a",
        "bf16";
        expected_case_id = "case1_benign_graph_v1",
    )
    configuration, inputs = golden_graph_request_sources(golden, execution)
    outputs = Tuple(
        backward_declaration(name, "out/$name.tensorpack") for
        name in ("backward_output", "gradient_snapshot")
    )
    request = cache_request("backward", configuration, inputs, outputs)
    bytes = golden["phase01_expected_backward"]
    budget = tensorpack_budget(
        maximum_file_byte_count = length(bytes),
        maximum_total_payload_byte_count = length(bytes),
    )
    records = authenticated_tensorpack(bytes; resource_budget = budget)
    return (;
        request,
        inputs,
        expected = Dict(record.name => record for record in records),
        expected_gradient = golden["phase01_expected_gradient_snapshot"],
    )
end

"""A repeat checks determinism on *this* route; only the canonical judge checks accuracy."""
function assert_golden_backward(fixture, execute)
    first, repeated = ntuple(_ -> execute(fixture.request, fixture.inputs), 2)
    for result in (first, repeated)
        @test result.exit_code == 0
        @test Tuple(output.reference.name for output in result.outputs) ==
              ("backward_output", "gradient_snapshot")
        @test Kamerton._authenticate_runner_result(fixture.request, result, nothing) ===
              nothing
    end
    @test Tuple(output.bytes for output in first.outputs) ==
          Tuple(output.bytes for output in repeated.outputs)
    backward, gradient = backward_records.(first.outputs)
    @test isdisjoint(keys(backward), keys(gradient))
    observed = merge(backward, gradient)
    @test Set(keys(observed)) == Set(keys(fixture.expected))
    for name in sort!(collect(keys(fixture.expected)))
        actual, expected = observed[name], fixture.expected[name]
        @test actual.dtype === expected.dtype && actual.shape == expected.shape
        distances = stored_float_distances(actual, expected)
        @test !isempty(distances)
        println(
            "JULIA_BACKWARD_DISTANCE $name exact=",
            count(iszero, distances),
            "/",
            length(distances),
            " max_distance=",
            maximum(distances),
        )
    end
    stores =
        Kamerton._runner_selftest_graph_store_records(observed, "canonical_backward_v1")
    judgment = calibrated_published_graph_judgment("1a", "phase01", "backward", stores)
    @test length(judgment["comparisons"]) == length(observed)
    assert_calibrated_comparison_pass(judgment)
    println(
        "JULIA_BACKWARD_REFERENCE gradient_snapshot_file_bytes_equal=",
        Kamerton._runner_bytes(first.outputs[2].bytes) == fixture.expected_gradient,
    )
    return first
end
