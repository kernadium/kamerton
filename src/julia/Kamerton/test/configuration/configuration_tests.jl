@testset "Should preserve exact identity when canonical configuration branches are admitted [$case_id]" for (
    case_id,
    include_optimizer,
    expected_byte_count,
    expected_sha256,
) in (
    ("training", true, TRAINING_CONFIGURATION_BYTE_COUNT, TRAINING_CONFIGURATION_SHA256),
    (
        "graph-only",
        false,
        GRAPH_ONLY_CONFIGURATION_BYTE_COUNT,
        GRAPH_ONLY_CONFIGURATION_SHA256,
    ),
)
    # Given: one canonical-reference configuration record and its frozen identity
    record = canonical_configuration_record(; include_optimizer = include_optimizer)
    payload = serialize_configuration(record)
    original_payload = copy(payload)

    # When: the mutable caller buffer is parsed, changed, and then validated
    parsed = parse_configuration(
        payload;
        expected_byte_count = expected_byte_count,
        expected_sha256 = expected_sha256,
    )
    fill!(payload, 0x00)
    decoded = validate_configuration(parsed)

    # Then: parsing retained an immutable snapshot and every frozen byte still agrees
    @test case_id in ("training", "graph-only")
    @test length(original_payload) == expected_byte_count
    @test configuration_sha256(original_payload) == expected_sha256
    @test decoded == record
    @test serialize_configuration(decoded) == original_payload
end

@testset "Should refuse malformed bytes when configuration admission is attempted [$case_id]" for (
    case_id,
    mutated_payload,
) in (
    (
        "duplicate-field",
        Vector{UInt8}(codeunits("{\"contract_id\":\"x\",\"contract_id\":\"y\"}")),
    ),
    ("nonfinite-number", Vector{UInt8}(codeunits("{\"contract_id\":NaN}"))),
    ("utf8-bom", UInt8[0xef, 0xbb, 0xbf, UInt8('{'), UInt8('}')]),
    ("invalid-utf8", UInt8[0xff]),
    (
        "trailing-newline",
        [
            serialize_configuration(
                canonical_configuration_record(; include_optimizer = true),
            );
            0x0a
        ],
    ),
)
    # Given: malformed bytes whose supplied outer identity honestly matches those bytes
    expected_sha256 = configuration_sha256(mutated_payload)

    # When: the configuration parser admits the candidate
    admission =
        () -> parse_configuration(
            mutated_payload;
            expected_byte_count = length(mutated_payload),
            expected_sha256 = expected_sha256,
        )

    # Then: strict JSON, duplicate, encoding, BOM, and canonical-byte checks fail closed
    @test_throws ConfigurationError admission()
end

@testset "Should refuse typed drift when a canonical number changes after materialization" begin
    # Given: canonical JSON whose learning rate is not stable under required binary32 materialization
    original_payload =
        serialize_configuration(canonical_configuration_record(; include_optimizer = true))
    original_text = String(copy(original_payload))
    mutated_text = replace(original_text, "0.009999999776482582" => "0.0100000001")
    mutated_payload = Vector{UInt8}(codeunits(mutated_text))

    # When: the authenticated canonical bytes are parsed and materialized into typed values
    parsed = parse_configuration(
        mutated_payload;
        expected_byte_count = length(mutated_payload),
        expected_sha256 = configuration_sha256(mutated_payload),
    )

    # Then: the typed-reserialization equality guard refuses silent numeric coercion
    @test_throws ConfigurationError validate_configuration(parsed)
end

@testset "Should match the published example when RFC 8785 canonicalization executes" begin
    # Given: the mixed literals, numbers, and escaped string from RFC 8785 section 3.2.2
    value = Dict{String,Any}(
        "numbers" => Any[333333333.33333329, 1.0e30, 4.50, 2.0e-3, 1.0e-27],
        "string" => string('€', '\$', Char(0x0f), '\n', "A'B", '"', '\\', '"', '/'),
        "literals" => Any[nothing, true, false],
    )
    expected = Vector{UInt8}(
        codeunits(
            "{\"literals\":[null,true,false]," *
            "\"numbers\":[333333333.3333333,1e+30,4.5,0.002,1e-27]," *
            "\"string\":\"€\$" *
            "\\u000f" *
            "\\n" *
            "A'B" *
            "\\\"" *
            "\\\\" *
            "\\\"" *
            "/\"}",
        ),
    )

    # When: the configuration-owned canonicalizer renders the independent standards vector
    observed = Kamerton._canonical_json(value)

    # Then: UTF-16 key order, ES6 numbers, controls, quotes, and slashes are byte-exact
    @test observed == expected
    for (bits, text) in (
        (0x3e5fffffffffffff, "2.980232238769531e-8"),
        (0x3e60000000000000, "2.9802322387695312e-8"),
        (0x3e60000000000001, "2.980232238769532e-8"),
        (0x040fffffffffffff, "4.104536801298376e-289"),
        (0x0410000000000000, "4.1045368012983762e-289"),
        (0x0410000000000001, "4.104536801298377e-289"),
    )
        @test String(Kamerton._canonical_json(reinterpret(Float64, bits))) == text
    end
end

@testset "Should refuse terminal newlines when closed configuration identities are checked" begin
    # Given: otherwise valid execution and seed identities with one terminal newline
    invalid_execution =
        () -> ExecutionConfiguration(
            engine_id = "none\n",
            backend_id = "none",
            provider_id = "none",
            configuration_id = "case1a_bf16",
            target_id = "none",
            device_id = "none",
            master_dtype = "fp32",
            compute_dtype = "bf16",
            accumulation_dtype = "fp64",
            storage_dtype = "bf16",
            materialization_permission = "none",
        )
    original_payload =
        serialize_configuration(canonical_configuration_record(; include_optimizer = true))
    mutated_text = replace(
        String(copy(original_payload)),
        "\"loss_identity\":\"softmax_cross_entropy\"" => "\"loss_identity\":\"softmax_cross_entropy\\n\"",
    )
    mutated_payload = Vector{UInt8}(codeunits(mutated_text))

    # When: direct construction and authenticated parsing reach the anchored boundaries
    parsed = parse_configuration(
        mutated_payload;
        expected_byte_count = length(mutated_payload),
        expected_sha256 = configuration_sha256(mutated_payload),
    )
    malformed_digest =
        () -> parse_configuration(
            original_payload;
            expected_byte_count = length(original_payload),
            expected_sha256 = configuration_sha256(original_payload) * "\n",
        )

    # Then: end-of-string means absolute end rather than the position before a newline
    @test mutated_payload != original_payload
    @test_throws ConfigurationError invalid_execution()
    @test_throws ConfigurationError validate_configuration(parsed)
    @test_throws ConfigurationError malformed_digest()
end

@testset "Should derive the exact inventory when parameter shapes are planned" begin
    # Given: a one-block graph with the optional output bias enabled
    model = ModelConfiguration(
        input_width = 3,
        model_width = 5,
        intermediate_width = 7,
        block_count = 1,
        output_width = 11,
        output_bias = true,
        rms_epsilon = 2.0^-20,
    )
    expected = (
        (
            "input_projection.weight",
            (5, 3),
            :matrix_weight,
            :input_projection_weight,
            nothing,
        ),
        (
            "blocks.00000000.normalization_scale",
            (5,),
            :normalization_scale,
            :block_normalization_scale,
            UInt64(0),
        ),
        (
            "blocks.00000000.up_projection.weight",
            (7, 5),
            :matrix_weight,
            :block_up_projection_weight,
            UInt64(0),
        ),
        (
            "blocks.00000000.gate_projection.weight",
            (7, 5),
            :matrix_weight,
            :block_gate_projection_weight,
            UInt64(0),
        ),
        (
            "blocks.00000000.down_projection.weight",
            (5, 7),
            :matrix_weight,
            :block_down_projection_weight,
            UInt64(0),
        ),
        (
            "final_normalization.normalization_scale",
            (5,),
            :normalization_scale,
            :final_normalization_scale,
            nothing,
        ),
        (
            "output_projection.weight",
            (11, 5),
            :matrix_weight,
            :output_projection_weight,
            nothing,
        ),
        ("output_projection.bias", (11,), :bias, :output_projection_bias, nothing),
    )

    # When: the O(1)-storage plan is traversed by stable logical index
    plan = plan_parameter_shapes(model)
    observed = Tuple(
        (
            descriptor.name.canonical_name,
            descriptor.shape.dimensions,
            descriptor.kind,
            descriptor.graph_role,
            descriptor.block_ordinal,
        ) for descriptor in plan
    )

    # Then: names, shapes, kinds, roles, ordinals, and ordering are exact
    @test observed == expected
    @test length(
        plan_parameter_shapes(
            ModelConfiguration(
                input_width = 1,
                model_width = 1,
                intermediate_width = 1,
                block_count = 100_000_000,
                output_width = 1,
                output_bias = false,
                rms_epsilon = 2.0^-20,
            ),
        ),
    ) == 400_000_003
end

@testset "Should refuse incoherent fields when a parameter descriptor is constructed [$case_id]" for (
    case_id,
    construction,
) in (
    (
        "kind-role",
        () -> ParameterShapeDescriptor(
            ParameterName("output_projection.weight"),
            TensorShape((11, 5)),
            :bias,
            :block_up_projection_weight,
            0,
        ),
    ),
    (
        "fixed-ordinal",
        () -> ParameterShapeDescriptor(
            ParameterName("output_projection.weight"),
            TensorShape((11, 5)),
            :matrix_weight,
            :output_projection_weight,
            0,
        ),
    ),
    (
        "wrong-rank",
        () -> ParameterShapeDescriptor(
            ParameterName("blocks.00000000.up_projection.weight"),
            TensorShape((5,)),
            :matrix_weight,
            :block_up_projection_weight,
            0,
        ),
    ),
    ("terminal-newline", () -> ParameterName("output_projection.weight\n")),
)
    # Given: one descriptor field is adjacent to, but inconsistent with, GRAPH-001

    # When: the exported immutable value boundary is invoked
    admission = construction

    # Then: incoherent configuration truth cannot be published
    @test_throws ConfigurationError admission()
end
