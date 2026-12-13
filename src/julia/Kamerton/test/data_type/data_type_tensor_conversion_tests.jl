@testset "Should directly convert without hidden materialization when each valid layout is supplied [$case_id]" for (
    case_id,
    view_class,
    destination_dtype,
) in (
    ("row-major-fp32", :contiguous_zero_offset_row_major, Kamerton.FP32),
    ("permuted-fp32", :transposed_or_permuted_zero_offset, Kamerton.FP32),
    ("offset-fp32", :offset_contiguous, Kamerton.FP32),
    ("strided-fp32", :strided_noncontiguous, Kamerton.FP32),
    ("row-major-bf16", :contiguous_zero_offset_row_major, Kamerton.BF16),
    ("permuted-bf16", :transposed_or_permuted_zero_offset, Kamerton.BF16),
    ("offset-bf16", :offset_contiguous, Kamerton.BF16),
    ("strided-bf16", :strided_noncontiguous, Kamerton.BF16),
)
    # Given: one protected fp64 view, exact route authority, and preserved source bits
    logical_values = Float64[1.0 -2.5 3.25; 4.5 0.0 -0.0]
    source = layout_tensor_view(logical_values, view_class)
    source_bits = reinterpret(UInt64, vec(copy(logical_values)))
    binding = authenticated_conversion_binding(destination_dtype)
    expected_bits =
        map(value -> destination_bits(convert_scalar(value, binding)), logical_values)

    # When: direct logical traversal produces one complete atomic result
    result = convert_tensor(source, binding)
    observed_bits = destination_bits.(collect(result.destination))

    # Then: output is fresh canonical storage with exact route and empty ordered copy disclosure
    @test tensor_view_class(source) === view_class
    @test observed_bits == expected_bits
    @test result.destination.shape_dimensions == source.shape_dimensions
    @test tensor_view_class(result.destination) === :contiguous_zero_offset_row_major
    @test !Base.mightalias(source, result.destination)
    @test reinterpret(UInt64, vec(collect(source))) == source_bits
    @test result.executed_route_disclosure.route_identity.destination_dtype ===
          destination_dtype
    @test result.materialization_records === ()
end

@testset "Should authenticate result disclosure when direct tensor conversion succeeds" begin
    # Given: one protected source and authenticated fp32 direct route
    source = layout_tensor_view(Float64[1 2; 3 4], :strided_noncontiguous)
    binding = authenticated_conversion_binding(Kamerton.FP32)

    # When: conversion returns its typed result and nested executed-route disclosure
    result = convert_tensor(source, binding)

    # Then: the destination and consumed authority match without depending on struct field order
    @test result.destination.element_dtype === Kamerton.FP32
    @test result.destination.shape_dimensions == source.shape_dimensions
    @test !Base.mightalias(source, result.destination)
    @test result.executed_route_disclosure.asset_identity.source_path ==
          Kamerton._SCALAR_CONVERSION_KAT_SOURCE_PATH
    @test result.executed_route_disclosure.route_identity.route_id ===
          Kamerton._FP64_TO_FP32_ROUTE_ID
    @test result.executed_route_disclosure.route_identity.source_dtype === Kamerton.FP64
    @test result.executed_route_disclosure.route_identity.destination_dtype ===
          Kamerton.FP32
    @test result.executed_route_disclosure.route_identity.rounding ===
          Kamerton._ROUND_TO_NEAREST_TIES_TO_EVEN
    @test result.materialization_records isa Tuple
    @test isempty(result.materialization_records)
end

@testset "Should preserve explicit FP32 words and refuse an already converted source when selecting FP64 to FP32" begin
    # Given: a strided FP64 view including signed zero, and an adjacent but invalid FP32 input.
    source = layout_tensor_view(Float64[1 -2.5; 3.25 -0.0], :strided_noncontiguous)
    adjacent = layout_tensor_view(Float32[1 2], :offset_contiguous)
    before = collect(adjacent)
    binding = authenticated_conversion_binding(Kamerton.FP32)
    # When: request exactly the same conversion for both sources.
    result = convert_tensor(source, binding)
    error = captured_test_failure(() -> convert_tensor(adjacent, binding))
    # Then: independent expected words include negative zero; the refused input stays intact.
    @test destination_bits.(collect(result.destination)) ==
          UInt32[0x3f800000 0xc0200000; 0x40500000 0x80000000]
    @test error isa DataTypeError
    @test collect(adjacent) == before
end

@testset "Should allocate nonaliasing fixed storage when repeated tensor conversions execute [$case_id]" for (
    case_id,
    destination_dtype,
) in (
    ("fp32", Kamerton.FP32),
    ("bf16", Kamerton.BF16),
)
    # Given: one borrowed source and a route executed twice
    source = layout_tensor_view(Float64[1 2; 3 4], :offset_contiguous)
    binding = authenticated_conversion_binding(destination_dtype)

    # When: both conversions allocate their destination TensorViews
    first_result = convert_tensor(source, binding)
    second_result = convert_tensor(source, binding)

    # Then: fixed owned allocations never alias the source or each other
    @test first_result.destination.storage_identity isa
          Kamerton.OwnedMemoryTensorStorageIdentity
    @test second_result.destination.storage_identity isa
          Kamerton.OwnedMemoryTensorStorageIdentity
    @test !Base.mightalias(source, first_result.destination)
    @test !Base.mightalias(first_result.destination, second_result.destination)
end

@testset "Should preserve every finite KAT when protected tensor conversion executes [$case_id]" for (
    case_id,
    destination_dtype,
    kats,
) in (
    ("fp32", Kamerton.FP32, FP32_SCALAR_CONVERSION_KATS),
    ("bf16", Kamerton.BF16, BF16_SCALAR_CONVERSION_KATS),
)
    # Given: all finite asset rows stored in one rank-one protected TensorView
    source_storage =
        Float64[reinterpret(Float64, UInt64(source_bits)) for (_, source_bits, _) in kats]
    source = native_tensor_view(
        source_storage;
        transform = NormalizedLayoutTransform((0,), (1,)),
    )
    expected_bits = [expected for (_, _, expected) in kats]
    binding = authenticated_conversion_binding(destination_dtype)
    expected_route_id =
        destination_dtype === Kamerton.FP32 ? Kamerton._FP64_TO_FP32_ROUTE_ID :
        Kamerton._FP64_TO_BF16_ROUTE_ID

    # When: rank-generic direct conversion traverses the logical TensorView
    result = convert_tensor(source, binding)

    # Then: every destination bit is asset-exact and no fallback is disclosed
    @test destination_bits.(collect(result.destination)) == expected_bits
    @test result.executed_route_disclosure.route_identity.route_id === expected_route_id
    @test result.executed_route_disclosure.route_identity.rounding ===
          Kamerton._ROUND_TO_NEAREST_TIES_TO_EVEN
    @test isempty(result.materialization_records)
end

@testset "Should expose no result when late protected tensor conversion is non-finite [$case_id]" for (
    case_id,
    destination_dtype,
    late_source_bits,
) in (
    ("fp32-late-nan", Kamerton.FP32, 0x7ff8000000000001),
    ("bf16-late-nan", Kamerton.BF16, 0x7ff8000000000001),
    ("bf16-late-infinity", Kamerton.BF16, 0x7ff0000000000000),
    ("fp32-late-overflow", Kamerton.FP32, 0x47effffff0000000),
    ("bf16-late-overflow", Kamerton.BF16, 0x47eff00000000000),
)
    # Given: a protected source whose final logical element requires checked-operator refusal
    source_storage = Float64[1.0, 2.0, reinterpret(Float64, UInt64(late_source_bits))]
    source_bits = reinterpret(UInt64, copy(source_storage))
    source = native_tensor_view(
        source_storage;
        transform = NormalizedLayoutTransform((0,), (1,)),
    )
    binding = authenticated_conversion_binding(destination_dtype)

    # When: conversion reaches finite source or result validation
    conversion = () -> convert_tensor(source, binding)

    # Then: no partial destination escapes and caller-owned source remains exact
    @test_throws DataTypeError conversion()
    @test reinterpret(UInt64, source_storage) == source_bits
end

@testset "Should validate without mutation when each protected tensor layout is finite [$case_id]" for (
    case_id,
    view_class,
) in (
    ("row-major", :contiguous_zero_offset_row_major),
    ("permuted", :transposed_or_permuted_zero_offset),
    ("offset", :offset_contiguous),
    ("strided", :strided_noncontiguous),
)
    # Given: one finite fp64 TensorView and matching finite-validation authority
    logical_values = Float64[1 -2; 3 -4]
    source = layout_tensor_view(logical_values, view_class)
    source_before = collect(source)
    binding = authenticated_finite_validation_binding(Kamerton.FP64)

    # When: validation directly traverses the protected logical view
    result = validate_finite(source, binding)

    # Then: zero-value success preserves every logical source value
    @test result === nothing
    @test collect(source) == source_before
end

@testset "Should validate each admitted finite scalar dtype when matching authority is present [$case_id]" for (
    case_id,
    dtype,
    value,
) in (
    ("bf16", Kamerton.BF16, BFloat16(0x3f80)),
    ("fp32", Kamerton.FP32, 1.0f0),
    ("fp64", Kamerton.FP64, 1.0),
    ("uint8", Kamerton.UINT8, UInt8(1)),
    ("int8", Kamerton.INT8, Int8(-1)),
    ("uint32", Kamerton.UINT32, UInt32(1)),
    ("uint64", Kamerton.UINT64, UInt64(1)),
)
    # Given: one closed numeric scalar and matching authenticated finite authority
    binding = authenticated_finite_validation_binding(dtype)

    # When: finite validation executes without sanitizing the value
    result = validate_finite(value, binding)

    # Then: success uses the charter-native zero-value form
    @test result === nothing
end

@testset "Should refuse a non-finite scalar when matching authority validates it [$case_id]" for (
    case_id,
    dtype,
    value,
) in (
    ("fp32-infinity", Kamerton.FP32, Float32(Inf)),
    ("fp64-nan", Kamerton.FP64, Float64(NaN)),
    ("bf16-nan", Kamerton.BF16, BFloat16(0x7fc0)),
)
    # Given: matching authenticated authority and one exact non-finite representation
    binding = authenticated_finite_validation_binding(dtype)

    # When: finite validation examines the scalar without canonicalization
    validation = () -> validate_finite(value, binding)

    # Then: non-finite success remains forbidden
    @test_throws DataTypeError validation()
end

@testset "Should reject dtype substitution when finite authority is consumed [$case_id]" for (
    case_id,
    value,
) in (
    ("scalar", 1.0f0),
    (
        "tensor",
        native_tensor_view(
            Float32[1, 2];
            transform = NormalizedLayoutTransform((0,), (1,)),
        ),
    ),
)
    # Given: fp64 authority paired with an fp32 scalar or protected tensor
    binding = authenticated_finite_validation_binding(Kamerton.FP64)

    # When: validation authenticates dtype before examining values
    validation = () -> validate_finite(value, binding)

    # Then: the mismatched authority is rejected without mutation
    @test_throws DataTypeError validation()
end

@testset "Should reject before storage access when finite-validation extent exceeds the process range" begin
    # Given: valid fp32 authority and a valid UInt64 descriptor wider than process indexing
    oversized_dimension = UInt64(typemax(Int)) + UInt64(1)
    source, identity = poisoned_tensor_view(
        Float32;
        shape_dimensions = (oversized_dimension, UInt64(1)),
        strides_elements = (UInt64(1), UInt64(1)),
        storage_extent_elements = oversized_dimension,
        axis_order = (UInt8(0), UInt8(1)),
    )
    binding = authenticated_finite_validation_binding(Kamerton.FP32)

    # When: finite validation preflights process extents before CartesianIndices or storage
    observed_error = captured_test_failure() do
        validate_finite(source, binding)
    end

    # Then: its public dtype boundary replaces InexactError without reading or writing storage
    @test observed_error isa DataTypeError
    @test !(observed_error isa InexactError)
    @test identity.read_count == 0
    @test identity.write_count == 0
end


@testset "Should reject before tensor conversion accesses storage when a storage address is unrepresentable [$case_id/$destination]" for (
    case_id,
    destination,
) in Iterators.product(
    ("offset-typemax-int", "offset-typemax-int-plus-one", "stride-reaches-typemax-int"),
    (Kamerton.FP32, Kamerton.BF16),
)
    # Given: one valid UInt64 descriptor whose maximum one-based address cannot fit Int
    source, identity = poisoned_process_address_view(Float64, case_id)
    binding = authenticated_conversion_binding(destination)
    escaped_result = Ref{Any}(nothing)

    # When: tensor conversion preflights every reachable storage address before allocation
    observed_error = captured_test_failure() do
        escaped_result[] = convert_tensor(source, binding)
    end

    # Then: the dtype boundary is atomic and no host conversion or storage access occurs
    @test observed_error isa DataTypeError
    @test !(observed_error isa InexactError)
    @test identity.read_count == 0
    @test identity.write_count == 0
    @test escaped_result[] === nothing
end


@testset "Should reject before finite validation accesses storage when a storage address is unrepresentable [$case_id]" for case_id in
                                                                                                                            (
    "offset-typemax-int",
    "offset-typemax-int-plus-one",
    "stride-reaches-typemax-int",
)
    # Given: matching authority and one valid descriptor outside process addressability
    source, identity = poisoned_process_address_view(Float32, case_id)
    binding = authenticated_finite_validation_binding(Kamerton.FP32)
    escaped_result = Ref{Any}(:not_called)

    # When: finite validation checks process addressability before CartesianIndices or reads
    observed_error = captured_test_failure() do
        escaped_result[] = validate_finite(source, binding)
    end

    # Then: the dtype boundary replaces host overflow with no read, write, or success result
    @test observed_error isa DataTypeError
    @test !(observed_error isa InexactError)
    @test identity.read_count == 0
    @test identity.write_count == 0
    @test escaped_result[] === :not_called
end


@testset "Should accept the largest representable one-based storage address when finite validation runs" begin
    # Given: one finite element at zero-based offset typemax(Int)-1 in virtual storage
    source, identity = boundary_readable_tensor_view(1.0f0)
    binding = authenticated_finite_validation_binding(Kamerton.FP32)

    # When: finite validation preflights and reads the adjacent valid process boundary
    result = validate_finite(source, binding)

    # Then: the descriptor remains executable at exact one-based index typemax(Int)
    @test result === nothing
    @test identity.read_indices == [typemax(Int)]
    @test identity.write_count == 0
end

@testset "Should visit the stepping walker's row-major order when a shape is walked lazily [$case_id]" for (
    case_id,
    shape_dimensions,
) in (
    ("rank-1", (UInt64(5),)),
    ("rank-2", (UInt64(2), UInt64(3))),
    ("rank-3", (UInt64(2), UInt64(3), UInt64(4))),
    ("unit-axes", (UInt64(1), UInt64(4), UInt64(1))),
)
    # Given: the indices the stepping walker produces, starting from the first element.
    stepped = Vector{NTuple{length(shape_dimensions),Int}}()
    logical_indices = fill(1, length(shape_dimensions))
    for _ = 1:prod(shape_dimensions)
        push!(stepped, Tuple(logical_indices))
        Kamerton._advance_row_major_indices!(logical_indices, shape_dimensions)
    end
    # When: the lazy walk the per-step tensor readers use visits the same shape.
    # collect keeps the walk's own array shape; vec gives its visiting order.
    walked = vec(collect(Kamerton._row_major_logical_indices(shape_dimensions)))
    # Then: both visit every index once, last axis fastest, as typed tuples.
    @test walked == stepped
    @test eltype(walked) == NTuple{length(shape_dimensions),Int}
end
