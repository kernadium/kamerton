isdefined(@__MODULE__, :layout_tensor_view) ||
    include("../tensor_view/layout_test_support.jl")

"""The FP32 product and final BF16 activation store used by the OpenBLAS graph."""
function openblas_bf16_output_words(backend, left, right)
    product = Kamerton.backend_gemm_f32_nn(backend, left, right)
    return reinterpret(UInt16, Kamerton.compute_activation_store(Core.BFloat16, product))
end

@testset "Should leave shared input storage alone and repeat an order-sensitive dot when OpenBLAS multiplies borrowed matrices" begin
    # Given: both roles borrow the same 2×2 matrix; the separate four-term dot is order-sensitive.
    backend = Kamerton.cpu_blas_backend()
    square = layout_tensor_view(Float32[1 2; 3 4], :offset_contiguous)
    left_words = UInt32[0xbedc6873, 0x3d526f1f, 0xbdf55ae6, 0x3ebb25a9]
    right_words = UInt32[0xbf0fd694, 0x41255ab0, 0x3d551283, 0x3f691df6]
    left = layout_tensor_view(
        reshape(reinterpret.(Float32, left_words), 1, 4),
        :offset_contiguous,
    )
    right = layout_tensor_view(
        reshape(reinterpret.(Float32, right_words), 4, 1),
        :offset_contiguous,
    )

    # When: use the same shipping GEMM for the square and both repetitions.
    squared = Kamerton.backend_gemm_f32_nn(backend, square, square)
    first_dot = only(Kamerton.backend_gemm_f32_nn(backend, left, right))
    second_dot = only(Kamerton.backend_gemm_f32_nn(backend, left, right))

    # Then: changing the result cannot change its source; repetition need not fix a BLAS reduction order.
    @test squared == Float32[7 10; 15 22]
    squared[1, 1] = 0
    @test collect(square) == Float32[1 2; 3 4]
    @test isfinite(first_dot)
    @test reinterpret(UInt32, first_dot) == reinterpret(UInt32, second_dot)
end

@testset "Should multiply BF16 views without changing their contents when OpenBLAS sees $layout" for layout in
                                                                                                     LAYOUT_VIEW_CLASSES
    # Given: a nonsymmetric matrix and an identity matrix in each supported view layout.
    values = UInt16[0x3f80 0x4000; 0x4040 0x4080]
    identity = UInt16[0x3f80 0x0000; 0x0000 0x3f80]
    left = layout_tensor_view(BFloat16.(values), layout)
    right = layout_tensor_view(BFloat16.(identity), layout)
    backend = Kamerton.cpu_blas_backend()

    # When: use the shipping matrix path, including its packing of noncontiguous views.
    first = openblas_bf16_output_words(backend, left, right)
    repeated = openblas_bf16_output_words(backend, left, right)

    # Then: every element retains its known word and neither borrowed operand changed.
    @test first == repeated == values
    @test destination_bits.(collect(left)) == values
    @test destination_bits.(collect(right)) == identity
end

@testset "Should preserve the smallest normal BF16 result when two OpenBLAS products cancel" begin
    # Given: exact BF16 operands whose dot product is the smallest normal BF16 number.
    left = layout_tensor_view(BFloat16.(UInt16[0x2381 0xa380]), :offset_contiguous)
    right = layout_tensor_view(BFloat16.(UInt16[0x2381; 0x2382;;]), :offset_contiguous)
    backend = Kamerton.cpu_blas_backend()
    # When: evaluate the actual product twice, including its BF16 store.
    first = openblas_bf16_output_words(backend, left, right)
    repeated = openblas_bf16_output_words(backend, left, right)
    # Then: permitting a native subnormal flush does not permit flushing a normal result.
    @test only(first) == only(repeated) == 0x0080
    @test destination_bits.(collect(left)) == UInt16[0x2381 0xa380]
    @test destination_bits.(collect(right)) == UInt16[0x2381; 0x2382;;]
end

@testset "Should keep tiny FP32 products when OpenBLAS multiplies [$left_value/$right_value]" for (
    left_value,
    right_value,
    expected_bits,
) in (
    (reinterpret(Float32, UInt32(1)), 1.0f0, UInt32(1)),
    (ldexp(1.0f0, -64), ldexp(1.0f0, -64), UInt32(0x00200000)),
)
    # Given: a stored subnormal times one, or two normal operands with a subnormal product.
    backend = Kamerton.cpu_blas_backend()
    left = layout_tensor_view(Float32[left_value;;], :offset_contiguous)
    right = layout_tensor_view(Float32[right_value;;], :offset_contiguous)
    # When: the same FP32 matrix entry accumulates each product twice.
    first = only(Kamerton.backend_gemm_f32_nn(backend, left, right))
    repeated = only(Kamerton.backend_gemm_f32_nn(backend, left, right))
    # Then: require the independent literal word, not just agreement between repeats.
    @test reinterpret(UInt32, first) == reinterpret(UInt32, repeated) == expected_bits
    @test only(left) === left_value
    @test only(right) === right_value
end

@testset "Should preserve BF16 matrix boundaries when OpenBLAS selects its declared mechanism [$width/$input_word/$layout]" for (
        width,
        input_word,
        multiplier_word,
        expected_word,
    ) in (
        (1, 0x0000, 0x3f80, 0x0000),
        (1, 0x237f, 0x3f80, 0x237f),
        (1, 0x2380, 0x3f80, 0x2380),
        (1, 0x3f80, 0x3f80, 0x3f80),
        (1, 0x0001, 0x3f80, 0x0001),
        (1, 0x1f80, 0x1f80, 0x0020),
        (64, 0x0001, 0x3f80, 0x0001),
        (64, 0x1f80, 0x1f80, 0x0020),
    ),
    layout in (:contiguous_zero_offset_row_major, :strided_noncontiguous)
    # Given: diagonal products with exact BF16 answers on both packed and strided inputs.
    input_words = zeros(UInt16, width, width)
    multiplier_words = zeros(UInt16, width, width)
    for index = 1:width
        input_words[index, index] = input_word
        multiplier_words[index, index] = multiplier_word
    end
    left = layout_tensor_view(BFloat16.(input_words), layout)
    right = layout_tensor_view(BFloat16.(multiplier_words), layout)
    installed = Kamerton.cpu_blas_backend()
    backends =
        installed.sbgemm_available ? (installed, Kamerton.CpuBlasBackend(false)) :
        (installed,)
    for backend in backends
        # When: run the installed mechanism and, if distinct, the real FP32-widening path.
        mechanism = Kamerton.backend_capabilities(backend).matrix_mechanism
        first = openblas_bf16_output_words(backend, left, right)
        repeated = openblas_bf16_output_words(backend, left, right)
        # Then: only native BF16 may flush a subnormal; never a normal or off-diagonal.
        @test mechanism == (
            backend.sbgemm_available ? :pinned_sbgemm_ftz_daz_permitted :
            :pinned_sgemm_widened_bf16
        )
        native_subnormal = backend.sbgemm_available && 0 < expected_word < 0x0080
        observed = first[1, 1]
        @test observed == expected_word || (native_subnormal && iszero(observed))
        @test all(
            first[row, col] == (row == col ? observed : 0) for row = 1:width, col = 1:width
        )
        @test repeated == first
        @test destination_bits.(collect(left)) == input_words
        @test destination_bits.(collect(right)) == multiplier_words
    end
end

@testset "Should reject a nonfinite prediction without changing the loaded model when OpenBLAS sees [$input_word/$factor_word]" for (
    input_word,
    factor_word,
    expected_error,
) in (
    (0x7f80, 0x3f80, :nonfinite_forward_input),
    (0x7fc0, 0x3f80, :nonfinite_forward_input),
    (0x7f7f, 0x4000, :nonfinite_forward_output),
)
    # Given: infinity, NaN or finite BF16 operands that overflow in the actual BLAS call.
    backend = Kamerton.cpu_blas_backend()
    left = layout_tensor_view(BFloat16[BFloat16(input_word);;], :offset_contiguous)
    right = layout_tensor_view(BFloat16[BFloat16(factor_word);;], :offset_contiguous)
    execution = cpu_blas_test_execution("default"; compute_dtype = :bf16)
    fixture = Kamerton._runner_prediction_support_fixture(execution)
    owner =
        Kamerton.compute_load_prediction(backend, fixture.configuration, fixture.parameters)
    # The first input projection multiplies column two by two.
    input = Array(reinterpret(Core.BFloat16, UInt16[0x0000 input_word]))
    # When: the raw accumulator sees the invalid product and the ordinary owner handles it.
    raw = Kamerton.backend_gemm_f32_nn(backend, left, right)
    failure = captured_test_failure(() -> Kamerton.compute_predict!(owner, input))
    # Then: the owner publishes nothing, does not advance and does not mutate any input.
    @test !isfinite(only(raw))
    @test failure isa DataTypeError && failure.code === expected_error
    @test owner.completed_count == 0
    @test reinterpret(UInt16, input) == UInt16[0x0000 input_word]
    @test destination_bits(only(left)) == input_word
    @test destination_bits(only(right)) == factor_word
end
