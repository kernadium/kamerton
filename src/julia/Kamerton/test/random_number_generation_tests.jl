@testset "Should match published words when an official Philox vector is applied [$case_id]" for (
    case_id,
    counter,
    key,
    expected,
) in (
    ("zero-vector", (0, 0, 0, 0), (0, 0), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)),
    (
        "all-ones-vector",
        (0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff),
        (0xffffffff, 0xffffffff),
        (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd),
    ),
    (
        "pi-derived-vector",
        (0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344),
        (0xa4093822, 0x299f31d0),
        (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1),
    ),
)
    # Given: one published Random123 counter, key, and four-word result

    # When: ten Philox rounds transform the supplied counter
    observed = philox4x32_10(counter, key)

    # Then: all output words agree with the independent published vector
    @test observed == expected
end

@testset "Should retain exact identities when an assigned random stream is constructed [$case_id]" for (
    case_id,
    stream_id,
) in (
    ("parameter-uniform-first", 0x1000000000000000),
    ("parameter-uniform-last", 0x1000000011e1a301),
    ("parameter-normal-first", 0x1800000000000000),
    ("parameter-normal-last", 0x18000008f0d180ff),
    ("input-zero", 0x2000000000000000),
    ("input-six", 0x2000000000000006),
    ("target-zero", 0x3000000000000000),
    ("target-six", 0x3000000000000006),
    ("neuron-reset-first", 0x4000000000000000),
    ("neuron-reset-last", 0x4ffffffd2d8cbcff),
    ("case-generation-first", 0x5000000000000000),
    ("case-generation-last", 0x5000000000000006),
)
    # Given: one exact PRNG-001 or SCEN-001 numeric stream assignment
    seed = 0x0123456789abcdef

    # When: immutable stream construction authenticates the assignment
    stream = construct_stream(; stream_id = stream_id, seed = seed)

    # Then: both explicit owning-context values survive without mutable cursor state
    @test stream.seed == seed
    @test stream.stream_id == stream_id
end

@testset "Should refuse unassigned identities when a random stream is constructed [$case_id]" for (
    case_id,
    stream_id,
) in (
    ("outside-domains", 0x0000000000000000),
    ("after-parameter-uniform", 0x1000000011e1a302),
    ("before-parameter-normal", 0x17ffffffffffffff),
    ("after-parameter-normal", 0x18000008f0d18100),
    ("unassigned-input", 0x2000000000000001),
    ("unassigned-target", 0x3000000000000002),
    ("unassigned-neuron-reset-tail", 0x4ffffffd2d8cbd00),
    ("after-case-generation", 0x5000000000000007),
)
    # Given: one numeric value outside every assigned consuming asset

    # When: factory and direct immutable construction each validate it
    factory = () -> construct_stream(; stream_id = stream_id, seed = 0)
    direct = () -> RandomStream(0, stream_id)

    # Then: public construction cannot bypass the stream registry
    @test_throws RandomInputError factory()
    @test_throws RandomInputError direct()
end

@testset "Should match frozen words when a random-access range is generated [$case_id]" for (
    case_id,
    stream_id,
    seed,
    word_offset,
    expected,
) in (
    (
        "first-block",
        0x1000000000000000,
        0x0000000000000000,
        UInt128(0),
        UInt32[0x587be05d, 0xccebb3d7, 0x5dd629ef, 0xbecefe79],
    ),
    (
        "nonzero-seed-high-counter",
        0x1000000000000000,
        0x0123456789abcdef,
        UInt128(0xdeadbeefcafebabe) * UInt128(4),
        UInt32[0x81c718f0, 0x3895b068, 0xfe299b7f, 0x560a3460],
    ),
    (
        "unaligned-block-crossing",
        0x1000000000000001,
        0x0123456789abcdef,
        UInt128(7),
        UInt32[0xde4f61da, 0xe89d747c, 0x423c7fd4, 0xf63cdd80, 0xf52fa462],
    ),
    (
        "low-counter-carry",
        0x1000000000000001,
        0x0123456789abcdef,
        UInt128(17_179_869_182),
        UInt32[0xe69f948e, 0x3000b431, 0x771ac95c, 0x566dbad2, 0x0faf7b80, 0x771ef76a],
    ),
    (
        "u66-terminal-words",
        0x1000000000000000,
        0x0000000000000000,
        (UInt128(1) << 66) - UInt128(2),
        UInt32[0x41a33495, 0x3ca5c064],
    ),
)
    # Given: one assigned stream and a retained random-access word range
    stream = construct_stream(; stream_id = stream_id, seed = seed)

    # When: fresh output is generated across its exact address interval
    observed =
        generate_words(stream; word_offset = word_offset, word_count = length(expected))

    # Then: key halves, counter halves, lanes, and boundary carries remain exact
    @test observed == expected
    @test observed !==
          generate_words(stream; word_offset = word_offset, word_count = length(expected))
end

@testset "Should match the normative word API when a checked address is read" begin
    # Given: a nonzero key, assigned stream, high counter, and every lane
    key = 0x0123456789abcdef
    stream_id = 0x1000000000000000
    block_counter = 0xdeadbeefcafebabe
    expected = (0x81c718f0, 0x3895b068, 0xfe299b7f, 0x560a3460)

    # When: the PRNG-001 philox_word_at surface reads each immutable coordinate
    observed = Tuple(philox_word_at(key, stream_id, block_counter, lane) for lane = 0:3)

    # Then: the normative API reproduces the retained high-address vector
    @test observed == expected
    @test decode_word_offset((UInt128(block_counter) << 2) + 3) ==
          (UInt64(block_counter), UInt8(3))
end

@testset "Should refuse before allocation when a random word range is invalid [$case_id]" for (
    case_id,
    word_offset,
    word_count,
) in (
    ("oversized-bigint-offset", big(1) << 200, 0),
    ("u66-offset-out-of-range", big(1) << 66, 0),
    ("u66-range-out-of-range", (big(1) << 66) - 1, 2),
    ("local-byte-capacity", 0, big(typemax(Int) ÷ sizeof(UInt32)) + 1),
    ("oversized-bigint-count", 0, big(1) << 200),
    ("boolean-offset", true, 0),
)
    # Given: one assigned stream and an invalid type, bound, range, or local capacity
    stream = construct_stream(; stream_id = 0x1000000000000000, seed = 0)

    # When: range validation runs before creating the destination array
    generation =
        () -> generate_words(stream; word_offset = word_offset, word_count = word_count)

    # Then: every arbitrary-precision input fails through the typed PRNG boundary
    @test_throws RandomInputError generation()
end

@testset "Should match frozen bits when a word is converted to a uniform fraction [$case_id]" for (
    case_id,
    word,
    expected_bits,
) in (
    ("zero", 0x00000000, 0x00000000),
    ("low-byte-truncation", 0x000000ff, 0x00000000),
    ("least-positive-step", 0x00000100, 0x33800000),
    ("half", 0x80000000, 0x3f000000),
    ("maximum", 0xffffffff, 0x3f7fffff),
)
    # Given: one PRNG word and its frozen full24 binary32 encoding

    # When: the word is converted into the closed-open interval
    observed_bits = reinterpret(UInt32, uniform_fraction(word))

    # Then: truncation and binary32 materialization are byte-exact
    @test observed_bits == expected_bits
end
