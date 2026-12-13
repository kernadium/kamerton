@testset "Should match frozen bytes when a TensorPack record is encoded and decoded" begin
    # Given: the independently derived one-record TensorPack v1 known answer
    record = TensorRecord(
        name = "a",
        dtype = Kamerton.UINT8,
        shape = (3,),
        payload = UInt8[0x00, 0x01, 0xff],
    )
    budget = tensorpack_budget()

    # When: the canonical writer and strict reader process the record
    encoded = write_tensor_pack((record,))
    decoded = read_tensor_pack(
        encoded;
        expected_sha256 = TENSORPACK_KNOWN_ANSWER_SHA256,
        resource_budget = budget,
    )

    # Then: exact wire bytes, digest, alignment, and logical content all agree
    @test encoded == TENSORPACK_KNOWN_ANSWER
    @test hash_tensor_pack(encoded) == TENSORPACK_KNOWN_ANSWER_SHA256
    @test decoded == (record,)
    @test write_tensor_pack(()) == EMPTY_TENSORPACK_KNOWN_ANSWER
    @test authenticated_tensorpack(EMPTY_TENSORPACK_KNOWN_ANSWER) == ()
end

@testset "Should preserve code and width when every TensorPack dtype mapping executes [$case_id]" for (
    case_id,
    dtype,
    expected_code,
    element_byte_count,
) in (
    ("fp32", Kamerton.FP32, 1, 4),
    ("fp64", Kamerton.FP64, 2, 8),
    ("fp16", Kamerton.FP16, 3, 2),
    ("bf16", Kamerton.BF16, 4, 2),
    ("uint8", Kamerton.UINT8, 5, 1),
    ("int8", Kamerton.INT8, 6, 1),
    ("uint32", Kamerton.UINT32, 7, 4),
    ("uint64", Kamerton.UINT64, 8, 8),
)
    # Given: two elements represented by one frozen dtype table row
    record = TensorRecord(
        name = "a",
        dtype = dtype,
        shape = (2,),
        payload = zeros(UInt8, 2 * element_byte_count),
    )

    # When: TensorPack-owned mapping, canonical encoding, and strict decoding traverse that dtype
    mapped_code = Kamerton._tensorpack_dtype_code(dtype)
    mapped_dtype = Kamerton._tensorpack_dtype_from_code(UInt8(expected_code))
    encoded = write_tensor_pack((record,))
    decoded = authenticated_tensorpack(encoded)

    # Then: both explicit mappings, wire code, payload width, and record survive exactly
    @test mapped_code == expected_code
    @test mapped_dtype == dtype
    @test encoded[35] == expected_code
    @test Kamerton._read_u64(encoded, 49) == 2 * element_byte_count
    @test decoded == (record,)
end

@testset "Should preserve scalar and sorted records when TensorPack is encoded" begin
    # Given: one rank-zero scalar and two reverse-ordered canonical tensor names
    scalar = TensorRecord(
        name = "scalar",
        dtype = Kamerton.FP64,
        shape = (),
        payload = zeros(UInt8, 8),
    )
    later = TensorRecord(
        name = "blocks.1",
        dtype = Kamerton.UINT8,
        shape = (1,),
        payload = UInt8[1],
    )
    earlier = TensorRecord(
        name = "blocks.0",
        dtype = Kamerton.UINT8,
        shape = (1,),
        payload = UInt8[0],
    )

    # When: scalar and reverse-order collections are encoded independently
    scalar_encoded = write_tensor_pack((scalar,))
    sorted_decoded = authenticated_tensorpack(write_tensor_pack((later, earlier)))

    # Then: rank-zero means one element and names use ascending ASCII byte order
    @test scalar_encoded[36] == 0
    @test Kamerton._read_u64(scalar_encoded, 41) == 1
    @test authenticated_tensorpack(scalar_encoded) == (scalar,)
    @test Tuple(record.name for record in sorted_decoded) == ("blocks.0", "blocks.1")
end

@testset "Should emit the standard checksum when a TensorPack payload is encoded" begin
    # Given: the CRC-32/ISO-HDLC ASCII check sequence
    record = TensorRecord(
        name = "a",
        dtype = Kamerton.UINT8,
        shape = (9,),
        payload = Vector{UInt8}(codeunits("123456789")),
    )

    # When: the canonical writer emits the record checksum
    encoded = write_tensor_pack((record,))

    # Then: the checksum field contains the frozen ISO-HDLC check value
    @test Kamerton._read_u32(encoded, 57) == 0xcbf43926
end

@testset "Should refuse hashing when a TensorPack payload is not an exact byte vector" begin
    # Given: a text value whose contents could otherwise be interpreted as bytes
    payload = "not-tensorpack-bytes"

    # When: the exact public hash operation validates its input boundary
    hashing = () -> hash_tensor_pack(payload)

    # Then: no implicit text encoding enters the authenticated file identity
    @test_throws TensorPackFormatError hashing()
end

@testset "Should refuse noncanonical values when TensorPack records are constructed [$case_id]" for (
    case_id,
    expected_error,
    construction,
) in (
    (
        "terminal-newline-name",
        TensorPackFormatError,
        () -> TensorRecord(
            name = "a\n",
            dtype = Kamerton.UINT8,
            shape = (1,),
            payload = UInt8[0],
        ),
    ),
    (
        "uint64-payload-overflow",
        TensorPackFormatError,
        () -> TensorRecord(
            name = "a",
            dtype = Kamerton.UINT64,
            shape = (typemax(UInt64),),
            payload = UInt8[],
        ),
    ),
    (
        "oversized-tensor-budget",
        TensorPackResourceError,
        () -> tensorpack_budget(maximum_tensor_count = big(1) << 32),
    ),
    (
        "duplicate-record-name",
        TensorPackFormatError,
        () -> begin
            record = TensorRecord(
                name = "a",
                dtype = Kamerton.UINT8,
                shape = (1,),
                payload = UInt8[0],
            )
            write_tensor_pack((record, record))
        end,
    ),
    ("foreign-record", TensorPackFormatError, () -> write_tensor_pack(("not-a-record",))),
)
    # Given: one name, shape, or resource value outside TENSORPACK-001

    # When: immutable writer-side value construction validates the candidate
    admission = construction

    # Then: no invalid record or resource budget is published
    @test_throws expected_error admission()
end

@testset "Should refuse field mutation when authenticated TensorPack bytes are decoded [$case_id]" for (
    case_id,
    offset,
    replacement,
) in (
    ("magic", 1, UInt8['X']),
    ("magic-padding-0", 13, UInt8[1]),
    ("magic-padding-1", 14, UInt8[1]),
    ("magic-padding-2", 15, UInt8[1]),
    ("magic-padding-3", 16, UInt8[1]),
    ("major-version", 17, UInt8[2, 0]),
    ("minor-version", 19, UInt8[1, 0]),
    ("zero-declared-tensors", 21, UInt8[0, 0, 0, 0]),
    ("two-declared-tensors", 21, UInt8[2, 0, 0, 0]),
    ("alignment", 25, UInt8[32, 0, 0, 0]),
    ("file-flags", 29, UInt8[1, 0, 0, 0]),
    ("empty-name", 33, UInt8[0, 0]),
    ("unknown-dtype", 35, UInt8[9]),
    ("rank-nine", 36, UInt8[9]),
    ("record-flags", 37, UInt8[1, 0, 0, 0]),
    ("element-count", 41, UInt8[4, 0, 0, 0, 0, 0, 0, 0]),
    ("payload-count", 49, UInt8[4, 0, 0, 0, 0, 0, 0, 0]),
    ("reserved", 61, UInt8[1, 0, 0, 0]),
    ("zero-dimension", 65, zeros(UInt8, 8)),
    ("name-grammar", 73, UInt8['A']),
    ("name-utf8", 73, UInt8[0xff]),
    ("padding", 74, UInt8[1]),
)
    # Given: one known-answer field is changed and the outer digest binds the mutation
    mutated = copy(TENSORPACK_KNOWN_ANSWER)
    mutated[offset:(offset+length(replacement)-1)] = replacement

    # When: strict decoding validates the authenticated mutated bytes
    decoding = () -> authenticated_tensorpack(mutated)

    # Then: every header, record, shape, name, and padding violation fails closed
    @test_throws TensorPackFormatError decoding()
end


@testset "Should refuse invalid digest identity when TensorPack bytes are decoded [$case_id]" for (
    case_id,
    expected_sha256,
) in (
    ("mismatch", repeat("0", 64)),
    ("uppercase", uppercase(TENSORPACK_KNOWN_ANSWER_SHA256)),
    ("terminal-newline", TENSORPACK_KNOWN_ANSWER_SHA256 * "\n"),
)
    # Given: valid TensorPack bytes paired with invalid outer authentication material

    # When: complete-file authentication runs before record parsing
    decoding =
        () -> read_tensor_pack(
            TENSORPACK_KNOWN_ANSWER;
            expected_sha256 = expected_sha256,
            resource_budget = tensorpack_budget(),
        )

    # Then: malformed or mismatched digest identity is a persisted-format refusal
    @test_throws TensorPackFormatError decoding()
end

@testset "Should refuse structural mutation when authenticated TensorPack bytes are decoded [$case_id]" for (
    case_id,
    mutated,
) in (
    ("truncated-header", TENSORPACK_KNOWN_ANSWER[1:20]),
    ("truncated-payload", TENSORPACK_KNOWN_ANSWER[1:(end-1)]),
    ("trailing-byte", [TENSORPACK_KNOWN_ANSWER; 0x00]),
    ("trailing-after-empty", [EMPTY_TENSORPACK_KNOWN_ANSWER; 0x00]),
)
    # Given: the complete file is truncated or extended under its own matching digest

    # When: the reader reaches file framing and containing-record validation
    decoding = () -> authenticated_tensorpack(mutated)

    # Then: neither truncation nor trailing bytes can be interpreted permissively
    @test_throws TensorPackFormatError decoding()
end

@testset "Should refuse before byte traversal when the TensorPack file budget is exceeded" begin
    # Given: an abstract byte vector whose indexing is poisoned and whose length exceeds budget
    payload = PoisonedBytes(1)
    budget = tensorpack_budget(maximum_file_byte_count = 0)

    # When: file-size admission runs before copy, digest traversal, or parsing
    decoding =
        () -> read_tensor_pack(
            payload;
            expected_sha256 = repeat("0", 64),
            resource_budget = budget,
        )

    # Then: the typed resource refusal wins without touching a byte
    @test_throws TensorPackResourceError decoding()
end

@testset "Should apply each TensorPack resource budget when its limit is exceeded [$case_id]" for (
    case_id,
    budget,
) in (
    ("file-bytes", tensorpack_budget(maximum_file_byte_count = 130)),
    ("tensor-count", tensorpack_budget(maximum_tensor_count = 0)),
    ("payload-bytes", tensorpack_budget(maximum_total_payload_byte_count = 2)),
)
    # Given: one explicit caller budget excludes the otherwise valid known answer

    # When: authenticated decoding reaches the corresponding resource boundary
    decoding =
        () -> read_tensor_pack(
            TENSORPACK_KNOWN_ANSWER;
            expected_sha256 = TENSORPACK_KNOWN_ANSWER_SHA256,
            resource_budget = budget,
        )

    # Then: excess bytes, records, or payload fail with the typed resource classification
    @test_throws TensorPackResourceError decoding()
end

@testset "Should prioritize payload budget when a TensorPack checksum is also corrupt" begin
    # Given: a CRC-corrupt payload that also exceeds the configured total-payload budget
    corrupted = copy(TENSORPACK_KNOWN_ANSWER)
    corrupted[57] = xor(corrupted[57], 0x01)
    budget = tensorpack_budget(maximum_total_payload_byte_count = 2)

    # When: metadata admission reaches the payload before checksum traversal
    decoding =
        () -> read_tensor_pack(
            corrupted;
            expected_sha256 = hash_tensor_pack(corrupted),
            resource_budget = budget,
        )

    # Then: resource admission happens before CRC work
    @test_throws TensorPackResourceError decoding()
end

@testset "Should return one record when an authenticated TensorPack name is requested" begin
    # Given: a canonical two-record pack and one requested first name
    requested =
        TensorRecord(name = "a", dtype = Kamerton.UINT8, shape = (1,), payload = UInt8[0])
    other =
        TensorRecord(name = "b", dtype = Kamerton.UINT8, shape = (1,), payload = UInt8[1])
    encoded = write_tensor_pack((requested, other))
    expected_sha256 = hash_tensor_pack(encoded)

    # When: the named reader validates the complete file and selects one metadata range
    observed = read_tensor_pack(
        encoded,
        "a";
        expected_sha256 = expected_sha256,
        resource_budget = tensorpack_budget(),
    )

    # Then: the exact public reader returns only the requested immutable record
    @test observed == requested
    @test_throws KeyError read_tensor_pack(
        encoded,
        "c";
        expected_sha256 = expected_sha256,
        resource_budget = tensorpack_budget(),
    )
end

@testset "Should reject unrelated corruption when one TensorPack name is requested" begin
    # Given: a two-record pack whose unrequested second payload has a corrupt CRC
    requested =
        TensorRecord(name = "a", dtype = Kamerton.UINT8, shape = (1,), payload = UInt8[0])
    other =
        TensorRecord(name = "b", dtype = Kamerton.UINT8, shape = (1,), payload = UInt8[1])
    corrupted = write_tensor_pack((requested, other))
    corrupted[end] = xor(corrupted[end], 0x01)

    # When: a named read requests only the first logical payload
    reading =
        () -> read_tensor_pack(
            corrupted,
            "a";
            expected_sha256 = hash_tensor_pack(corrupted),
            resource_budget = tensorpack_budget(),
        )

    # Then: complete-file validation still rejects the unrelated payload corruption
    @test_throws TensorPackFormatError reading()
end

@testset "Should refuse corruption when a TensorPack payload checksum is changed" begin
    # Given: the known-answer bytes with only the stored CRC field changed
    corrupted = copy(TENSORPACK_KNOWN_ANSWER)
    corrupted[57] = xor(corrupted[57], 0x01)
    budget = tensorpack_budget()

    # When: outer SHA authentication succeeds and record verification reaches the CRC
    decoding =
        () -> read_tensor_pack(
            corrupted;
            expected_sha256 = hash_tensor_pack(corrupted),
            resource_budget = budget,
        )

    # Then: inner payload corruption is independently refused
    @test_throws TensorPackFormatError decoding()
end

@testset "Should match write_tensor_pack digests when streaming entries and reading CodeUnits payloads" begin
    # Given: mutable Vector{UInt8} and immutable Base.CodeUnits{UInt8,String} TensorRecord payloads
    mutable_bytes = UInt8[0x01, 0x02, 0x03, 0x04]
    from_mutable = TensorRecord(
        name = "z.scalar_vec",
        dtype = Kamerton.UINT32,
        shape = (1,),
        payload = mutable_bytes,
    )
    mutable_bytes[1] = 0xff
    immutable_backing = String(UInt8[0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0xc0])
    from_codeunits = TensorRecord(
        name = "a.matrix",
        dtype = Kamerton.FP32,
        shape = (1, 2),
        payload = codeunits(immutable_backing),
    )
    scalar_rec = TensorRecord(
        name = "m.scalar",
        dtype = Kamerton.UINT8,
        shape = (),
        payload = UInt8[0x2a],
    )

    # When: records are serialized, decoded from CodeUnits, and hashed via the streaming entry helper
    encoded = write_tensor_pack((from_mutable, from_codeunits, scalar_rec))
    expected_sha = hash_tensor_pack(encoded)
    encoded_string = String(copy(encoded))
    decoded_cu = read_tensor_pack(
        codeunits(encoded_string);
        expected_sha256 = expected_sha,
        resource_budget = tensorpack_budget(),
    )
    streamed_sha = Kamerton._hash_tensor_pack_entries((
        (;
            name = r.name,
            dtype = r.dtype,
            shape = r.shape,
            payload = codeunits(r.payload_storage),
        ) for r in (from_mutable, from_codeunits, scalar_rec)
    ),)

    # Then: mutable inputs remain defensively copied, immutable CodeUnits are reused, and streaming matches byte-for-byte
    @test Kamerton._payload_bytes(from_mutable) == UInt8[0x01, 0x02, 0x03, 0x04]
    @test from_codeunits.payload_storage === immutable_backing
    @test decoded_cu == (from_codeunits, scalar_rec, from_mutable)
    @test streamed_sha == expected_sha
    dup_entries = (
        (; name = "a", dtype = Kamerton.UINT8, shape = (UInt64(1),), payload = UInt8[0x01]),
        (; name = "a", dtype = Kamerton.UINT8, shape = (UInt64(1),), payload = UInt8[0x02]),
    )
    dup_err = try
        Kamerton._hash_tensor_pack_entries(dup_entries)
        nothing
    catch caught
        caught
    end
    @test dup_err isa TensorPackFormatError &&
          occursin("duplicate tensor name", dup_err.message)
    bad_len = ((;
        name = "a",
        dtype = Kamerton.UINT32,
        shape = (UInt64(1),),
        payload = UInt8[0x01],
    ),)
    len_err = try
        Kamerton._hash_tensor_pack_entries(bad_len)
        nothing
    catch caught
        caught
    end
    @test len_err isa TensorPackFormatError &&
          occursin("tensor payload byte count mismatch", len_err.message)

    for (invalid_entry, expected_substring) in (
        (
            (; name = "a", dtype = Kamerton.UINT8, shape = (UInt64(0),), payload = UInt8[]),
            "tensor dimension must be positive u64",
        ),
        (
            (; name = "a", dtype = Kamerton.UINT8, shape = (0,), payload = UInt8[]),
            "tensor dimension must be positive u64",
        ),
        (
            (;
                name = "a",
                dtype = Kamerton.UINT8,
                shape = ntuple(_ -> UInt64(1), 9),
                payload = UInt8[0x01],
            ),
            "tensor rank must be in [0,8]",
        ),
        (
            (;
                name = "Bad Name",
                dtype = Kamerton.UINT8,
                shape = (UInt64(1),),
                payload = UInt8[0x01],
            ),
            "tensor name is outside the canonical grammar",
        ),
        (
            (;
                name = "",
                dtype = Kamerton.UINT8,
                shape = (UInt64(1),),
                payload = UInt8[0x01],
            ),
            "tensor name byte count must be in [1,512]",
        ),
        (
            (;
                name = "a",
                dtype = Kamerton.UINT8,
                shape = (typemax(UInt64), UInt64(2)),
                payload = UInt8[],
            ),
            "overflows unsigned 64-bit arithmetic",
        ),
        (
            (; name = "a", dtype = :invalid, shape = (UInt64(1),), payload = UInt8[0x01]),
            "tensor dtype is unknown",
        ),
        (
            (;
                name = "a",
                dtype = Kamerton.UINT8,
                shape = [UInt64(1)],
                payload = UInt8[0x01],
            ),
            "tensor shape must be an immutable tuple",
        ),
        (
            (; name = "a", dtype = Kamerton.UINT8, shape = (UInt64(1),), payload = "x"),
            "tensor payload must be bytes",
        ),
    )
        err = try
            Kamerton._hash_tensor_pack_entries((invalid_entry,))
            nothing
        catch caught
            caught
        end
        @test err isa TensorPackFormatError && occursin(expected_substring, err.message)
    end
end
