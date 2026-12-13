@testset "Should retain wire authentication and publication in caller-owned native ports when the native consumer boundary authenticates training sources" begin
    # Given: an initialized graph generation and original input/target artifacts.
    configuration, _, _, _, input, target = native_phase_fixture()
    sources = Kamerton._runner_native_phase_sources(configuration, input, target)
    # When: the native source boundary authenticates original request artifacts
    # Then: retain wire authentication and publication in caller-owned native ports
    @test sources.input_name == input.reference.name
    @test sources.target_name == target.reference.name
    decoded = sources.source_tensor()
    @test decoded.input isa TensorView{Float32,2}
    @test decoded.target isa TensorView{Float32,2}
    @test decoded.input_sha256 == input.reference.sha256
    @test decoded.target_sha256 == target.reference.sha256
    @test decoded.failure === Kamerton._runner_native_error
    for code in (
        :operation_not_implemented,
        :invalid_cache_encoding,
        :invalid_capture_encoding,
        :capabilities_execution_failed,
        :snapshot_binding_failed,
    )
        failure = decoded.failure(code, "original refusal")
        @test failure isa RunnerError
        @test failure.code === code && failure.message == "original refusal"
    end
    @test decoded.input[1, 1] == 0.25f0
    @test decoded.target[1, 1] == 0.1f0
    malformed = native_phase_artifact(Float32[0.25], (UInt64(1), UInt64(1)))
    refused = Kamerton._runner_native_phase_sources(configuration, malformed, target)
    @test_throws RunnerError refused.source_tensor()
    foreign = RunnerArtifactPayload(input.reference, Kamerton._runner_bytes(input.bytes))
    @test foreign.reference.sha256 == decoded.input_sha256
    declaration = RunnerOutputDeclaration(
        "output",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "out/output.tensorpack",
    )
    request = parse_request(
        Kamerton._canonical_json(
            RunnerTestSupport.request_document(
                verb = "forward",
                expected_outputs = (declaration,),
            ),
        ),
    )
    record = TensorRecord(
        name = "output",
        dtype = Kamerton.FP32,
        shape = (UInt64(1),),
        payload = UInt8[0x00, 0x00, 0x80, 0x3e],
    )
    observed_names = Ref{Tuple}()
    native_forward = (names, _, _) -> begin
        observed_names[] = names
        (record,)
    end
    outputs = Kamerton._runner_native_forward_outputs(
        request,
        configuration,
        (; output_names = ("output",)),
        native_forward,
    )
    @test observed_names[] == ("output",)
    @test only(outputs) isa RunnerArtifactPayload
    @test only(outputs).reference.path == declaration.path
    @test only(outputs).reference.contract_id == declaration.contract_id
    @test only(outputs).reference.media_type == declaration.media_type
    @test Kamerton._runner_bytes(only(outputs).bytes) == write_tensor_pack((record,))
end
