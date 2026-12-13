function semantic_record_document(kind)
    core = Kamerton
    if kind === :initialization
        configuration = optimizer_test_record()
        record = test_initialization_record(configuration.model_configuration)
        return Dict(core._parse_json(encode_initialization_record(record)).members)
    end
    event = OptimizerResetEvent(
        "a"^64,
        "b"^64,
        "c"^64,
        "0x0123456789abcdef",
        :adamw32,
        ((
            block_number = UInt64(0),
            intermediate_index = UInt64(1),
            neuron_reset_generation = UInt32(1),
            update_cohort_ordinal = UInt64(2),
            up_projection_row_sha256 = "d"^64,
            gate_projection_row_sha256 = "e"^64,
            down_projection_column_sha256 = "f"^64,
        ),),
        "1"^64,
        "2"^64,
        "3"^64,
        "4"^64,
    )
    return Dict(core._parse_json(core._encode_reset_event(event)).members)
end

function semantic_record_decode(kind, payload)
    return kind === :initialization ?
           decode_initialization_record(
        payload;
        expected_byte_count = length(payload),
        expected_sha256 = initialization_record_sha256(payload),
    ) : Kamerton._decode_reset_event(payload)
end

@testset "Should preserve exact record facts when $kind uses uniform semantic maps" for kind in
                                                                                        (
    :initialization,
    :neuron_reset,
)
    # Given: real record constructors and the exact frozen uniform record-key declaration.
    core = Kamerton
    document = semantic_record_document(kind)
    candidate = Dict(
        core._parse_json(
            read(joinpath(core._runner_repository_root(), "spec/decisions/PRNG-001.json")),
        ).members,
    )
    semantic =
        Dict(Dict(candidate["normative_value"].members)["semantic_law_identities"].members)
    representation = Dict(semantic["representation"].members)
    key_name =
        kind === :initialization ? "initialization_record_keys" : "neuron_reset_event_keys"
    expected = Dict(representation[key_name].members)
    bytes = core._canonical_json(document)
    # When: the actual ordinary decoder admits and canonically re-encodes this shape.
    restored = semantic_record_decode(kind, bytes)
    encoded =
        kind === :initialization ? encode_initialization_record(restored) :
        core._encode_reset_event(restored)
    # Then: uniform maps and every seed/action/lineage/state/slice byte remain exact.
    @test encoded == bytes
    for category in ("spec_versions", "file_format_versions", "protocol_versions")
        observed = Dict(document[category].members)
        @test sort(collect(keys(observed))) == expected[category]
        @test all(
            pair -> core._consumed_versions()[category][first(pair)] == last(pair),
            observed,
        )
    end
    @test !haskey(document, "prng_decision")
    @test !haskey(document, "decision_sha256")
    @test document["parameter_seed"] ==
          (kind === :initialization ? "0x0000000000000000" : "0x0123456789abcdef")
    if kind === :neuron_reset
        @test restored.action_identity_sha256 == "a"^64
        @test restored.policy_identity_sha256 == "c"^64
        @test restored.pre_generation_ledger_sha256 == "3"^64
        @test restored.post_generation_ledger_sha256 == "4"^64
        @test restored.selected_slices[1].down_projection_column_sha256 == "f"^64
    end
end

@testset "Should refuse $mutation when $kind receives incompatible record meanings" for kind in
                                                                                        (
        :initialization,
        :neuron_reset,
    ),
    mutation in (:missing, :unknown, :changed, :unused_extra, :old_shape)
    # Given: an independently authenticated mutation of the current closed record.
    core = Kamerton
    document = semantic_record_document(kind)
    category = Dict(document["spec_versions"].members)
    if mutation === :missing
        delete!(category, "initialization")
    elseif mutation === :unknown
        category["unrecognized_law"] = "unrecognized_law_v1"
    elseif mutation === :changed
        category["initialization"] = "foreign_initialization_v1"
    elseif mutation === :unused_extra
        category = Dict(document["file_format_versions"].members)
        category["activation_cache"] = "activation_cache_v1"
    else
        for name in ("spec_versions", "file_format_versions", "protocol_versions")
            delete!(document, name)
        end
        document[kind === :initialization ? "prng_decision" : "decision_sha256"] =
            kind === :initialization ?
            Dict{String,Any}(
                "decision_id" => "PRNG-001",
                "revision" => 4,
                "sha256" => "e96ef44213168caaaa07b354441545660c5ef5e37edc9bc85301e6b4c47dc0da",
            ) :
            Dict{String,Any}(
                "OPT-AGE-001" => "cc467faba3601ecf3775913b3677d2eb8b7a7cc48d33a4737de4745c78a1d54e",
                "PRNG-001" => "e96ef44213168caaaa07b354441545660c5ef5e37edc9bc85301e6b4c47dc0da",
            )
    end
    mutation === :old_shape || (
        document[mutation === :unused_extra ? "file_format_versions" : "spec_versions"] = category
    )
    bytes = core._canonical_json(document)
    # When: actual record admission reaches the semantic or closed-shape guard.
    failure = captured_test_failure(() -> semantic_record_decode(kind, bytes))
    # Then: the correct persisted-record taxonomy refuses; no old-shape default or relabelling exists.
    @test failure isa (kind === :initialization ? ConfigurationError : OptimizerError)
    @test occursin(
        mutation === :old_shape ? "fields are incomplete or unknown" : "version",
        sprint(showerror, failure),
    )
    kind === :neuron_reset && @test failure.code === :invalid_persisted_state
end

@testset "Should retain reset custody when $variant traverses semantic authority and material ports" for variant in
                                                                                                         (
    :adamw32,
    :hybrid_blockwise_adamw8bit,
)
    # Given: a small ordinary state, real initialization lineage and the actual runner material port.
    core = Kamerton
    record = optimizer_test_record(; optimizer_variant = variant)
    model = record.model_configuration
    initialization = optimizer_test_initialization(record)
    parameters = initialize_parameters(model, test_initialization_input(0))
    current = OptimizerStateAndLedger(
        create_state(record.optimizer_configuration, model, parameters),
        NeuronResetGenerationLedger(initialization.sha256),
    )
    bindings, request = optimizer_test_reset_request(record, parameters, current)
    provider = core._InitializationResetMaterialProvider(record, initialization)
    before = dump_state(bindings, current)
    # When: ordinary reset construction authenticates and encodes its new semantic event.
    candidate = reset_state(
        model,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        provider,
    )
    restored = core._decode_reset_event(Vector{UInt8}(codeunits(candidate.event_payload)))
    after = dump_state(bindings, current)
    # Then: exact material/state custody remains intact and only a private fresh generation is prepared.
    @test before == after
    @test candidate.parameter_registry.parameter_generation_id !=
          parameters.parameter_generation_id
    @test restored.action_identity_sha256 == request.authorities.action_identity_sha256
    @test restored.initialization_event_identity_sha256 == initialization.sha256
    @test restored.pre_generation_ledger_sha256 ==
          request.authorities.generation_ledger_sha256
    @test restored.post_generation_ledger_sha256 == candidate.generation_ledger_sha256
    @test bytes2hex(core.sha256(codeunits(candidate.event_payload))) ==
          candidate.event_sha256
    @test core._encode_reset_event(restored) == codeunits(candidate.event_payload)
end

@testset "Should reject an unsupported law when a reset authority reaches admission" begin
    # Given: a valid reset authority and a same-shape but unrecognized semantic identity.
    core = Kamerton
    record = optimizer_test_record()
    authorities = OptimizerResetAuthorityValues(
        configuration_identity = CONFIGURATION_CONTRACT_ID,
        configuration_sha256 = "a"^64,
        current_parameter_generation_id = "b"^64,
        parameter_seed_identity = "0x0000000000000000",
        generation_ledger_sha256 = "c"^64,
        initialization_event_identity_sha256 = "d"^64,
        action_identity_sha256 = "e"^64,
        neuron_reset_prng_identity = "unrecognized_neuron_reset_v1",
    )
    # When: ordinary authority validation runs before any materializer or optimizer work.
    failure = captured_test_failure(
        () -> core._authenticate_reset_authority_values(
            record.model_configuration,
            "a"^64,
            authorities,
        ),
    )
    # Then: missing semantic authority is not a device refusal or a rule-digest alias.
    @test failure isa OptimizerError
    @test failure.code === :invalid_reset_authority
    @test failure.message == "reset seed or PRNG authority is invalid"
end
