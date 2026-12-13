function borrowed_vector_tensor_view(
    storage::Vector{Element};
    logical_element_count = length(storage),
    storage_offset_elements = 0,
) where {Element}
    return TensorView(
        storage;
        rank = 1,
        shape_dimensions = (logical_element_count,),
        strides_elements = (1,),
        storage_offset_elements = storage_offset_elements,
        storage_extent_elements = length(storage),
        axis_order = (0,),
        transform = NormalizedLayoutTransform((0,), (1,)),
        element_dtype = Kamerton._storage_element_dtype(Element),
    )
end

@testset "Should refuse a stale read when borrowed Array storage shrinks" begin
    # Given: one admitted view over caller-owned resizable Array storage
    storage = Float32[1, 2, 3]
    view = borrowed_vector_tensor_view(storage)

    # When: the caller shrinks the retained Array before the next logical read
    resize!(storage, 2)
    observed_error = captured_test_failure() do
        view[2]
    end

    # Then: extent revalidation refuses before any unchecked storage access
    @test observed_error isa TensorViewError
    @test observed_error isa TensorViewError &&
          observed_error.code === :storage_extent_mismatch
    @test storage == Float32[1, 2]
end

@testset "Should refuse a stale write when borrowed Array storage grows" begin
    # Given: one admitted identity over caller-owned resizable Array storage
    storage = Float32[1, 2, 3]
    view = borrowed_vector_tensor_view(storage)

    # When: the caller grows the Array before requesting direct adapter access
    resize!(storage, 5)
    observed_error = captured_test_failure() do
        write_storage_element!(view.storage_identity, 9.0f0, 1)
    end

    # Then: extent revalidation refuses without modifying the admitted prefix
    @test observed_error isa TensorViewError
    @test observed_error isa TensorViewError &&
          observed_error.code === :storage_extent_mismatch
    @test storage[1:3] == Float32[1, 2, 3]
end

@testset "Should refuse a stale view when Array relocation preserves the declared extent" begin
    # Given: one admitted borrowed view and its exact allocation address
    storage = Float32[1, 2, 3, 4]
    stale_view = borrowed_vector_tensor_view(storage)
    admitted_address = stale_view.storage_identity.data_address

    # When: bounded growth relocates the Array and it is shrunk back to the declared extent
    relocated = false
    for growth_element_count in (1_000_000, 4_000_000, 16_000_000)
        resize!(storage, growth_element_count)
        relocated = UInt(pointer(storage)) != admitted_address
        relocated && break
    end
    resize!(storage, 4)
    current_view = borrowed_vector_tensor_view(storage)
    read_error = captured_test_failure() do
        stale_view[1]
    end
    alias_error = captured_test_failure() do
        Base.mightalias(stale_view, current_view)
    end

    # Then: pointer identity catches staleness even though element extent matches again
    @test relocated
    @test UInt(pointer(storage)) != admitted_address
    @test read_error isa TensorViewError
    @test read_error isa TensorViewError && read_error.code === :storage_identity_mismatch
    @test alias_error isa TensorViewError
    @test alias_error isa TensorViewError && alias_error.code === :storage_identity_mismatch
end

@testset "Should preserve alias identity when distinct views borrow one unchanged Array" begin
    # Given: two overlapping descriptors over one Array and one equal-valued separate Array
    shared_storage = Float32[1, 2, 3, 4]
    first_view = borrowed_vector_tensor_view(shared_storage; logical_element_count = 3)
    second_view = borrowed_vector_tensor_view(
        shared_storage;
        logical_element_count = 3,
        storage_offset_elements = 1,
    )
    separate_view = borrowed_vector_tensor_view(copy(shared_storage))

    # When: allocation identity and alias queries compare the admitted descriptors
    shared_identity = isequal(first_view.storage_identity, second_view.storage_identity)
    shared_alias = Base.mightalias(first_view, second_view)
    separate_alias = Base.mightalias(first_view, separate_view)

    # Then: wrapper identity cannot hide sharing or invent aliasing for separate storage
    @test first_view !== second_view
    @test shared_identity
    @test hash(first_view.storage_identity) == hash(second_view.storage_identity)
    @test shared_alias
    @test !separate_alias
end
