# NAMESPACE-001 configuration checks use digest-authenticated golden configurations,
# the .NET codec oracle payloads that test_support
# pins (863 B 08c49258…, 591 B 6655af55…); and the .NET suite's closed-record mutations, applied
# textually and re-canonicalized exactly as the .NET tests do.
golden_configuration_admit(bytes) = validate_configuration(
    parse_configuration(
        bytes;
        expected_byte_count = length(bytes),
        expected_sha256 = configuration_sha256(bytes),
    ),
)

@testset "Should admit and reserialize golden configuration $roster_id [$numeric_mode] byte for byte when given one authenticated golden configuration exactly as the canonical generator wrote it" for (
        roster_id,
        case_id,
    ) in GOLDEN_CONFIGURATION_ROSTERS,
    numeric_mode in ("fp32", "bf16")
    # Given: one authenticated golden configuration exactly as the canonical generator wrote it.
    bytes = initialization_golden_case(roster_id, case_id, numeric_mode)["configuration"][1]

    # When: the Julia codec admits it and serializes the admitted record.
    record = golden_configuration_admit(bytes)

    # Then: the canonical form round-trips to identical bytes.
    @test serialize_configuration(record) == bytes
end

@testset "Should reject .NET oracle configuration mutation [$case_id] when given the .NET oracle payload for its branch and one textual closed-record mutation" for (
    case_id,
    graph_only,
    old,
    new,
) in (
    (
        "unknown-model-field",
        false,
        "\"rms_epsilon\":9.5367431640625e-7}",
        "\"rms_epsilon\":9.5367431640625e-7,\"unknown\":0}",
    ),
    (
        "unknown-graph-only-optimizer-field",
        true,
        "\"optimizer_configuration\":null",
        "\"optimizer_configuration\":{\"unknown_optimizer_field\":\"graph_only\"}",
    ),
    (
        "unknown-training-optimizer-field",
        false,
        "\"variant_payload\":{}",
        "\"unknown_optimizer_field\":\"training\"",
    ),
    ("training-missing-field", false, "\"beta_one\":0.8999999761581421,", ""),
    (
        "model-unexpected-seed",
        false,
        "\"model_width\":8,",
        "\"model_width\":8,\"parameter_seed\":\"0x0000000000000123\",",
    ),
    (
        "model-unexpected-loss",
        false,
        "\"model_width\":8,",
        "\"model_width\":8,\"loss_identity\":\"softmax_cross_entropy\",",
    ),
    (
        "model-unexpected-batch",
        false,
        "\"model_width\":8,",
        "\"model_width\":8,\"batch_size\":4,",
    ),
    (
        "missing-workload",
        false,
        ",\"workload_configuration\":{\"batch_size\":4,\"loss_identity\":\"softmax_cross_entropy\"}",
        "",
    ),
    ("workload-missing-loss", false, ",\"loss_identity\":\"softmax_cross_entropy\"", ""),
    ("workload-extra", false, "\"batch_size\":4,", "\"batch_size\":4,\"extra\":0,"),
    ("workload-zero-batch", false, "\"batch_size\":4,", "\"batch_size\":0,"),
)
    # Given: the .NET oracle payload for its branch and one textual closed-record mutation.
    payload = serialize_configuration(
        canonical_configuration_record(; include_optimizer = !graph_only),
    )
    @test configuration_sha256(payload) ==
          (graph_only ? GRAPH_ONLY_CONFIGURATION_SHA256 : TRAINING_CONFIGURATION_SHA256)
    text = String(copy(payload))
    @test occursin(old, text)
    mutated = Kamerton._canonical_json(
        Kamerton._parse_json(Vector{UInt8}(codeunits(replace(text, old => new)))),
    )

    # When: the mutated canonical bytes are admitted under their own honest identity.
    action = () -> golden_configuration_admit(mutated)

    # Then: closed-schema validation refuses every unexpected or missing field.
    @test mutated != payload
    @test_throws ConfigurationError action()
end
