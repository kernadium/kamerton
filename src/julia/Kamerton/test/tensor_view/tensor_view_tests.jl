isdefined(@__MODULE__, :layout_tensor_view) || include("layout_test_support.jl")

struct FixtureTensorStorageIdentity <: AbstractTensorStorageIdentity{Float32}
    storage::Vector{Float32}
    allocation_id::Symbol
end

Kamerton.storage_extent_elements(identity::FixtureTensorStorageIdentity) =
    UInt64(length(identity.storage))
Kamerton.storage_element_dtype(::FixtureTensorStorageIdentity) = Kamerton.FP32
Kamerton.read_storage_element(identity::FixtureTensorStorageIdentity, index::Int) =
    identity.storage[index]

function Kamerton.write_storage_element!(
    identity::FixtureTensorStorageIdentity,
    value::Float32,
    index::Int,
)
    identity.storage[index] = value
    return nothing
end

Base.isequal(left::FixtureTensorStorageIdentity, right::FixtureTensorStorageIdentity) =
    left.allocation_id === right.allocation_id
Base.hash(identity::FixtureTensorStorageIdentity, seed::UInt) =
    hash(identity.allocation_id, seed)

"""Case rows `(case_id, first_view_class, second_view_class)` for a two-operand operator.

Each admitted `layout_tensor_view` class is applied to one operand while the other operand
stays contiguous row-major; case IDs name the varied role and class.
"""
function single_operand_view_class_cases(first_role, second_role)
    row_major = :contiguous_zero_offset_row_major
    view_classes = (
        ("row-major", row_major),
        ("permuted", :transposed_or_permuted_zero_offset),
        ("offset", :offset_contiguous),
        ("strided", :strided_noncontiguous),
    )
    first_cases = Tuple(
        ("$first_role-$name", view_class, row_major) for (name, view_class) in view_classes
    )
    second_cases = Tuple(
        ("$second_role-$name", row_major, view_class) for
        (name, view_class) in view_classes
    )
    return (first_cases..., second_cases...)
end

function admit_square_layout(
    storage;
    rank = 2,
    shape_dimensions = (2, 2),
    strides_elements = (2, 1),
    storage_offset_elements = 0,
    storage_extent_elements = length(storage),
    axis_order = (0, 1),
    transform = NormalizedLayoutTransform((0, 1), (1, 1)),
    element_dtype = Kamerton.FP32,
)
    return TensorView(
        storage;
        rank = rank,
        shape_dimensions = shape_dimensions,
        strides_elements = strides_elements,
        storage_offset_elements = storage_offset_elements,
        storage_extent_elements = storage_extent_elements,
        axis_order = axis_order,
        transform = transform,
        element_dtype = element_dtype,
    )
end

@testset "Should expose all nine fields when every LAYOUT-001 view class is admitted" begin
    # Given: one exact logical tensor encoded in each of the four valid descriptor classes
    logical_values = Float32[1 2; 3 4]
    views = [
        layout_tensor_view(logical_values, view_class) for view_class in LAYOUT_VIEW_CLASSES
    ]

    # When: ordered classification and logical addressing execute over the descriptors
    observed_classes = tensor_view_class.(views)
    observed_values = collect.(views)

    # Then: every class is unique and every descriptor retains the exact nine-field contract
    @test observed_classes == collect(LAYOUT_VIEW_CLASSES)
    @test all(values -> values == logical_values, observed_values)
    @test fieldnames(typeof(first(views))) == (
        :rank,
        :shape_dimensions,
        :strides_elements,
        :storage_offset_elements,
        :storage_extent_elements,
        :storage_identity,
        :axis_order,
        :transform,
        :element_dtype,
    )
    @test all(view -> view.rank == UInt8(2), views)
    @test length(unique(view.storage_identity for view in views)) == 4
end

@testset "Should expose one scalar when a rank-zero TensorView is admitted" begin
    # Given: one rank-zero host Array and the unique empty normalized transform
    scalar_storage = fill(7.0f0)
    scalar_transform = NormalizedLayoutTransform((), ())

    # When: the native Array adapter authenticates its complete descriptor
    scalar_view = native_tensor_view(scalar_storage; transform = scalar_transform)

    # Then: rank, shape, strides, class, and scalar access preserve rank-zero semantics
    @test scalar_view.rank == UInt8(0)
    @test scalar_view.shape_dimensions == ()
    @test scalar_view.strides_elements == ()
    @test scalar_view.axis_order == ()
    @test scalar_view.transform === scalar_transform
    @test tensor_view_class(scalar_view) === :contiguous_zero_offset_row_major
    @test scalar_view[] == 7.0f0
end

@testset "Should retain static rank when validated tensor fields are constructed" begin
    # Given: tuple and vector descriptors whose two-axis rank is already validated
    dimensions = UInt64[2, 3]
    strides_elements = (UInt64(3), UInt64(1))
    axis_order = UInt8[0, 1]

    # When: field admission receives the transform's static rank rather than a runtime integer
    shape = @inferred Kamerton._shape_tuple(dimensions, Val(2))
    strides = @inferred Kamerton._stride_tuple(strides_elements, Val(2))
    axes = @inferred Kamerton._layout_axis_tuple(axis_order, Val(2), "axis_order")

    # Then: exact tuple types and rank-zero descriptors retain the same validation semantics
    @test shape === (UInt64(2), UInt64(3))
    @test strides === strides_elements
    @test axes === (UInt8(0), UInt8(1))
    @test (@inferred Kamerton._shape_tuple((), Val(0))) === ()
    @test (@inferred Kamerton._stride_tuple((), Val(0))) === ()
    @test (@inferred Kamerton._layout_axis_tuple((), Val(0), "axis_order")) === ()
    @test_throws TensorViewError Kamerton._shape_tuple(dimensions, Val(1))
    @test_throws TensorViewError Kamerton._stride_tuple(strides_elements, Val(1))
    @test_throws TensorViewError Kamerton._layout_axis_tuple(
        axis_order,
        Val(1),
        "axis_order",
    )
end

@testset "Should use an external storage identity when a backend adapter extends the support seam" begin
    # Given: one backend-shaped identity implemented without a backend package dependency
    identity = FixtureTensorStorageIdentity(Float32[1, 2, 3, 4], :fixture_allocation)

    # When: TensorView validates and reads through only the public storage-support methods
    view = TensorView(
        identity;
        rank = 2,
        shape_dimensions = (2, 2),
        strides_elements = (2, 1),
        storage_offset_elements = 0,
        storage_extent_elements = 4,
        axis_order = (0, 1),
        transform = NormalizedLayoutTransform((0, 1), (1, 1)),
        element_dtype = Kamerton.FP32,
    )
    observed = collect(view)
    write_storage_element!(identity, 9.0f0, 2)

    # Then: the descriptor retains the backend identity and both access directions dispatch to it
    @test observed == Float32[1 2; 3 4]
    @test view.storage_identity === identity
    @test view[1, 2] == 9.0f0
end

@testset "Should retain complete provenance when a native strided view is adapted zero-copy" begin
    # Given: a Julia parent matrix, a positive-step offset slice, and an explicit transform
    parent_storage = reshape(Float32.(1:12), 3, 4)
    native_slice = @view parent_storage[2:3, 1:2:3]
    parent_view = native_tensor_view(
        parent_storage;
        transform = NormalizedLayoutTransform((0, 1), (1, 1)),
    )
    slice_transform = NormalizedLayoutTransform((0, 1), (1, 2))

    # When: the adapter authenticates native pointer, extent, strides, axes, and transform
    slice_view = native_tensor_view(native_slice; transform = slice_transform)

    # Then: the descriptor retains the parent identity and reads without materialization
    @test slice_view.shape_dimensions == (UInt64(2), UInt64(2))
    @test slice_view.strides_elements == (UInt64(1), UInt64(6))
    @test slice_view.storage_offset_elements == UInt64(1)
    @test slice_view.storage_extent_elements == UInt64(12)
    @test slice_view.storage_identity == parent_view.storage_identity
    @test slice_view.axis_order == (UInt8(1), UInt8(0))
    @test slice_view.transform === slice_transform
    @test tensor_view_class(slice_view) === :strided_noncontiguous
    @test collect(slice_view) == Float32[2 8; 3 9]
    parent_storage[2, 1] = 42
    @test slice_view[1, 1] == 42
end

@testset "Should record permutation when a native transpose is adapted zero-copy" begin
    # Given: a zero-offset Julia transpose and its exact source-axis permutation
    parent_storage = reshape(Float32.(1:12), 3, 4)
    native_transpose = transpose(parent_storage)
    parent_view = native_tensor_view(
        parent_storage;
        transform = NormalizedLayoutTransform((0, 1), (1, 1)),
    )
    transpose_transform = NormalizedLayoutTransform((1, 0), (1, 1))

    # When: the native adapter validates the permutation against physical element strides
    transposed_view = native_tensor_view(native_transpose; transform = transpose_transform)

    # Then: provenance changes while the parent allocation identity remains exact
    @test transposed_view.storage_identity == parent_view.storage_identity
    @test transposed_view.storage_offset_elements == UInt64(0)
    @test transposed_view.axis_order == (UInt8(0), UInt8(1))
    @test transposed_view.transform === transpose_transform
    @test tensor_view_class(transposed_view) === :transposed_or_permuted_zero_offset
    @test collect(transposed_view) == collect(native_transpose)
end

# Named mutation rows separate fixture construction from each executed behavior.
const TENSOR_DESCRIPTOR_MUTATIONS = (
    (
        "rank-length",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; shape_dimensions = (4,)),
        :rank_mismatch,
    ),
    (
        "axis-duplicate",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; axis_order = (0, 0)),
        :invalid_permutation,
    ),
    (
        "transform-axis-duplicate",
        () -> NormalizedLayoutTransform((0, 0), (1, 1)),
        :invalid_permutation,
    ),
    (
        "axis-order-mismatch",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; axis_order = (1, 0)),
        :axis_order_mismatch,
    ),
    (
        "bounds",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; storage_offset_elements = 1),
        :out_of_bounds,
    ),
    (
        "negative-offset",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; storage_offset_elements = -1),
        :out_of_bounds,
    ),
    (
        "overlap",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; strides_elements = (1, 1)),
        :overlapping_elements,
    ),
    (
        "zero-stride",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; strides_elements = (0, 1)),
        :zero_stride,
    ),
    (
        "negative-stride",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; strides_elements = (-1, 1)),
        :negative_stride,
    ),
    (
        "zero-transform-step",
        () -> NormalizedLayoutTransform((0, 1), (1, 0)),
        :zero_transform_step,
    ),
    (
        "storage-extent",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; storage_extent_elements = 3),
        :storage_extent_mismatch,
    ),
    (
        "arithmetic-overflow",
        () -> admit_square_layout(
            Float32[1, 2, 3, 4];
            strides_elements = (typemax(UInt64), 1),
        ),
        :extent_overflow,
    ),
    (
        "zero-dimension",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; shape_dimensions = (0, 2)),
        :dimension_mismatch,
    ),
    (
        "element-dtype-mismatch",
        () -> admit_square_layout(Float32[1, 2, 3, 4]; element_dtype = Kamerton.FP64),
        :unsupported_view_or_dtype,
    ),
    (
        "transform-rank-mismatch",
        () -> admit_square_layout(
            Float32[1, 2, 3, 4];
            transform = NormalizedLayoutTransform((0,), (1,)),
        ),
        :rank_mismatch,
    ),
)

@testset "Should reject admission when one load-bearing descriptor field is mutated [$case_id]" for (
        case_id,
        candidate,
        expected_code,
    ) in TENSOR_DESCRIPTOR_MUTATIONS
    # Given: one mutation of a valid complete nine-field descriptor
    original_storage = Float32[1, 2, 3, 4]

    # When: the sole validating constructor attempts admission
    observed_error = captured_test_failure() do
        candidate()
    end

    # Then: a stable typed reason rejects it without touching unrelated storage
    @test observed_error isa TensorViewError
    @test observed_error.code === expected_code
    @test original_storage == Float32[1, 2, 3, 4]
end

@testset "Should refuse missing or forged provenance when native adaptation is requested [$case_id]" for (
        case_id,
        candidate,
        expected_code,
    ) in let storage =
            Float32[1 2; 3 4]
        (
            ("missing-transform", () -> native_tensor_view(storage), :missing_transform),
            (
                "forged-transform",
                () -> native_tensor_view(
                    storage;
                    transform = NormalizedLayoutTransform((1, 0), (1, 1)),
                ),
                :transform_mismatch,
            ),
            (
                "negative-native-stride",
                () -> native_tensor_view(
                    @view(storage[2:-1:1, :]);
                    transform = NormalizedLayoutTransform((0, 1), (1, 1)),
                ),
                :negative_stride,
            ),
        )
    end
    # Given: a native candidate without complete positive-stride provenance

    # When: zero-copy adaptation authenticates the candidate
    observed_error = captured_test_failure() do
        candidate()
    end

    # Then: no inferred transform or hidden copy weakens the public descriptor
    @test observed_error isa TensorViewError
    @test observed_error.code === expected_code
end
