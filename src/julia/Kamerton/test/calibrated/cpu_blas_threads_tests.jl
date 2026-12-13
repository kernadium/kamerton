# These tests call the same FP32-accumulating OpenBLAS core as the graph products.
# (rows, shared, columns): tiny and threshold-adjacent products, rows and columns not divisible
# by common thread counts, tall, wide, long shared dimensions, and a shared-dimension sweep on
# both sides of OpenBLAS's threaded tail rule.
const OPENBLAS_PRODUCT_SHAPES = (
    (3, 5, 7),
    (64, 64, 64),
    (64, 64, 65),
    (101, 99, 103),
    (257, 129, 263),
    (2049, 129, 33),
    (33, 129, 2049),
    (31, 4099, 29),
    (512, 512, 512),
    (
        (128, shared, 128) for shared in (
            255,
            256,
            257,
            300,
            383,
            384,
            385,
            500,
            511,
            512,
            513,
            700,
            767,
            768,
            769,
            1000,
            1023,
            1025,
            1500,
            2049,
            3000,
        )
    )...,
)

function openblas_product_operands(storage, shape, orientation)
    rows, shared, columns = shape
    left_transposed, right_transposed = orientation
    left_shape = left_transposed ? (shared, rows) : (rows, shared)
    right_shape = right_transposed ? (columns, shared) : (shared, columns)
    # Use full FP32 mantissas or their high 16 bits so the reduction order is visible.
    function value(row, column, salt)
        single = Float32(sin(0.37 * row + 1.13 * column + salt))
        return storage === Float32 ? single :
               reinterpret(Core.BFloat16, UInt16(reinterpret(UInt32, single) >> 16))
    end
    left = [value(row, col, 0.1) for row = 1:left_shape[1], col = 1:left_shape[2]]
    right = [value(row, col, 0.7) for row = 1:right_shape[1], col = 1:right_shape[2]]
    flags = (UInt8(left_transposed ? 'T' : 'N'), UInt8(right_transposed ? 'T' : 'N'))
    return (; flags, shape, left, right)
end

function openblas_product_words(backend, product, thread_count)
    blas = Kamerton.LinearAlgebra.BLAS
    blas.set_num_threads(thread_count)
    @test blas.get_num_threads() == thread_count
    rows, shared, columns = product.shape
    result = Kamerton._cpu_blas_gemm_f32(
        backend,
        product.flags...,
        rows,
        columns,
        shared,
        product.left,
        product.right,
    )
    return reinterpret(UInt32, vec(result))
end

const OPENBLAS_STORAGE_TYPES = (Float32, Core.BFloat16)

@testset "Should repeat each product when OpenBLAS uses its launcher thread count [$storage/$shape]" for storage in
                                                                                                         OPENBLAS_STORAGE_TYPES,
    shape in OPENBLAS_PRODUCT_SHAPES
    # Given: the physical-core count the public launcher uses, with a floor of two.
    with_host_launcher_blas() do
        backend = Kamerton.cpu_blas_backend()
        caps = Kamerton.backend_capabilities(backend)
        topology = Kamerton.allowed_physical_cores_with_basis()
        @test caps.blas_threads == max(2, topology.count)
        @test caps.blas_threads_basis ==
              Kamerton._cpu_blas_topology_basis(topology.count, topology.basis)
        for orientation in ((true, true), (true, false), (false, false))
            product = openblas_product_operands(storage, shape, orientation)
            # When: run identical inputs at two threads and twice at the launcher's count.
            two = openblas_product_words(backend, product, 2)
            first = openblas_product_words(backend, product, caps.blas_threads)
            repeated = openblas_product_words(backend, product, caps.blas_threads)
            # Then: the same setup repeats; Cooperlake also matches its two-thread result.
            @test repeated == first
            @test caps.blas_kernel_set != "Cooperlake" || first == two
        end
    end
end

@testset "Should distinguish long and short reductions when one OpenBLAS thread replaces two" begin
    # Given: the long shared dimension and the short control, in the measured orientation.
    backend = Kamerton.cpu_blas_backend()
    long = openblas_product_operands(Float32, (31, 4099, 29), (true, true))
    short = openblas_product_operands(Float32, (64, 64, 64), (true, true))
    with_host_launcher_blas() do
        # When: the same library runs both products with each thread setting.
        long_one = openblas_product_words(backend, long, 1)
        long_two = openblas_product_words(backend, long, 2)
        short_one = openblas_product_words(backend, short, 1)
        short_two = openblas_product_words(backend, short, 2)
        # Then: the single-thread driver changes the long tail, not the short product.
        @test long_one != long_two
        @test short_one == short_two
    end
end

# These names are available in the pinned x86-64 OpenBLAS. Other architectures
# exercise their own loaded kernel rather than forcing an x86 kernel name.
const OPENBLAS_KERNELS = Sys.ARCH === :x86_64 ? ("Haswell", "Sandybridge") : (nothing,)

@testset "Should report the loaded OpenBLAS kernel when the launcher is included [$kernel]" for kernel in
                                                                                                OPENBLAS_KERNELS
    # Given: include the public entry without sending it an execution request.
    entrypoint = normpath(joinpath(@__DIR__, "../../bin/julia.jl"))
    probe = """
    using Kamerton
    before = Kamerton.LinearAlgebra.BLAS.get_num_threads()
    include($(repr(entrypoint)))
    caps = Kamerton.backend_capabilities(Kamerton.cpu_blas_backend())
    print(join((before, caps.blas_threads, caps.blas_threads_basis, caps.blas_kernel_set), '|'))
    """
    command = `$(Base.julia_cmd()) --startup-file=no --history-file=no --project=$(Base.active_project()) -e $probe`
    command = addenv(command, "OPENBLAS_NUM_THREADS" => "1")
    kernel === nothing || (command = addenv(command, "OPENBLAS_CORETYPE" => kernel))
    # When: read what the fresh process actually loaded under the selected kernel setting.
    before, after, basis, observed = split(read(command, String), '|')
    # Then: the include does not replace the caller's pin; the capability names the kernel.
    @test before == after == "1"
    @test basis == "runtime_pin"
    @test !isempty(observed) && observed != "unreported"
    native_kernel =
        Kamerton.backend_capabilities(Kamerton.cpu_blas_backend()).blas_kernel_set
    @test observed == something(kernel, native_kernel)
end
