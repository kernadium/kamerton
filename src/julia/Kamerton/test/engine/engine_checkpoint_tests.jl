@testset "Should revoke a live cache only when an authenticated checkpoint is adopted" begin
    # Given: a genuine generation and an issued cache authority attached to its owner.
    engine = initialize(engine_model(), test_initialization_input(0))
    saved = dump_state(engine)
    prior_registry = engine.parameter_registry
    authority = Kamerton._new_forward_authority()
    cache = Kamerton.ActivationCache(
        prior_registry.parameter_generation_id,
        "batch-state",
        FP32_DIAGNOSTIC,
        saved.artifact.sha256,
        authority,
        Val(:owned),
    )
    engine.activation_cache = cache
    damaged = copy(saved.bytes)
    damaged[end] ⊻= UInt8(1)

    # When: the caller first supplies corrupted bytes, then the genuine checkpoint.
    @test_throws TensorPackFormatError load_state!(engine, damaged, saved.artifact)
    @test engine.parameter_registry === prior_registry
    @test engine.activation_cache === cache
    @test Kamerton._require_forward_authority(authority) === nothing
    load_state!(engine, saved.bytes, saved.artifact)

    # Then: a successful load (even of equal bytes) invalidates the preceding authority.
    @test engine.activation_cache === nothing
    @test engine.forward_state === nothing
    @test engine.parameter_registry.parameter_generation_id ==
          prior_registry.parameter_generation_id
    stale = captured_test_failure(() -> Kamerton._require_forward_authority(authority))
    @test stale isa EngineError && stale.code === :stale_or_missing_cache
    @test dump_state(engine).bytes == saved.bytes
end

@testset "Should retain a semantic generation when checkpoint bytes authenticate separately" begin
    # Given: valid parameter bytes whose persisted semantic generation is not their payload digest
    model = engine_model()
    source = initialize(model, test_initialization_input(0))
    payload_dump = dump_state(source)
    semantic_generation = ParameterGenerationId("a5"^32)
    semantic_artifact = EngineStateArtifact(
        byte_count = payload_dump.artifact.byte_count,
        sha256 = payload_dump.artifact.sha256,
        parameter_generation_id = semantic_generation,
    )
    target = initialize(model, test_initialization_input(0))
    prior_registry = target.parameter_registry
    corrupted = copy(payload_dump.bytes)
    corrupted[end] = xor(corrupted[end], UInt8(1))

    # When: corruption refuses before adoption and the authenticated payload is then loaded
    refusal = captured_test_failure(() -> load_state!(target, corrupted, semantic_artifact))
    registry_after_refusal = target.parameter_registry
    load_state!(target, payload_dump.bytes, semantic_artifact)
    round_trip = dump_state(target)

    # Then: the payload fingerprint remains exact and the independent semantic join survives
    @test refusal isa TensorPackFormatError
    @test registry_after_refusal === prior_registry
    @test target.parameter_registry.parameter_generation_id.value ==
          semantic_generation.value
    @test round_trip.bytes == payload_dump.bytes
    @test round_trip.artifact.sha256 == payload_dump.artifact.sha256
    @test round_trip.artifact.parameter_generation_id.value == semantic_generation.value
end
