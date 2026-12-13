@testset "Should project authenticated String graph-store names without changing records when retained graph stores are projected by canonical role" begin
    # Given: independently specified records and their canonical protocol names.
    core = Kamerton
    names = (
        "logits",
        "block.0.normalization_scale",
        "final_normalization.normalization_scale",
        "input_gradient",
        "loss",
    )
    records = Dict(
        name => TensorRecord(;
            name,
            dtype = core.FP32,
            shape = (UInt64(1),),
            payload = UInt8[0x00, 0x00, 0x80, 0x3f],
        ) for name in names
    )
    forward = core._runner_selftest_graph_store_records(records, "canonical_forward_v1")
    # When: the canonical role projection consumes retained graph records
    # Then: project authenticated String graph-store names without changing records
    @test Set(keys(forward)) == Set(("output_projection", names[2:end]...))
    @test forward["output_projection"] === records["logits"]
    backward = core._runner_selftest_graph_store_records(records, "canonical_backward_v1")
    @test Set(keys(backward)) == Set((
        "logits_gradient",
        "block.0.normalization.scale_gradient",
        "final_normalization.scale_gradient",
        "input_projection.input_gradient",
        "loss",
    ))
    @test backward["block.0.normalization.scale_gradient"] === records[names[2]]
    @test backward["final_normalization.scale_gradient"] === records[names[3]]
    @test backward["input_projection.input_gradient"] === records[names[4]]
    @test backward["loss"] === records[names[5]]
    @test core._runner_selftest_backward_store_name(names[3]) ==
          "final_normalization.scale_gradient"
end
