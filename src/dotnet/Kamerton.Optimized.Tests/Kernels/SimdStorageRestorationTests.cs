using System;
using System.Numerics;
using System.Runtime.Intrinsics;
using Kamerton.DataTypes;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Exact storage controls for full-width and fallback dotnet_optimized registers.</summary>
public sealed class SimdStorageRestorationTests
{
    /// <summary>Verifies capabilities describe the register width actually selected.</summary>
    [Fact]
    public void ShouldReportSupportedFullWidthWhenVectorRouteIsResolved()
    {
        // Given: The runtime exposes hardware support independently of Vector&lt;T&gt; policy.
        int expected = Vector512.IsHardwareAccelerated ? Vector512<float>.Count : Vector<float>.Count;
        float[] values = new float[expected];
        Array.Fill(values, 1.0F);

        // When: The project-owned vector route adds one actual register.
        float[] result = new float[expected];
        int executed = SimdExecution.Add<float>(values, values, result);
        KernelExecutionRoute route = KernelExecutionRoute.Capture(
            Kamerton.Optimized.Configuration.ExecutionConfigurations.Float32Route
        );

        // Then: The reported count is exactly the supported, executed lane count.
        Assert.Equal(expected, SimdExecution.LaneCount);
        Assert.Equal(expected, executed);
        Assert.StartsWith(
            Vector512.IsHardwareAccelerated
                ? "system_runtime_intrinsics_vector512_fp32_"
                : "system_numerics_vector_fp32_",
            route.ElementwiseRouteIdentity,
            StringComparison.Ordinal
        );
        Assert.All(result, value => Assert.Equal(2.0F, value));
    }

    /// <summary>Verifies ties, subnormals, negative values, and signed zero on both widths.</summary>
    [Fact]
    public void ShouldMatchScalarRoundingWhenVectorStoresDropLowBits()
    {
        // Given: Independent bit-pattern cases include even/odd ties and exponent carries.
        uint[] cases =
        [
            0U,
            0x80000000U,
            1U,
            0x80000001U,
            0x00007FFFU,
            0x00008000U,
            0x00008001U,
            0x80007FFFU,
            0x80008000U,
            0x80008001U,
            0x007FFFFFU,
            0x00800000U,
            0x3F807FFFU,
            0x3F808000U,
            0x3F808001U,
            0x3F817FFFU,
            0x3F818000U,
            0x3F818001U,
            0xBF807FFFU,
            0xBF808000U,
            0xBF808001U,
            0xBF817FFFU,
            0xBF818000U,
            0xBF818001U,
            0x3FFF8000U,
            0x7F7F0000U,
            0xFF7F0000U,
            0x7F7F7FFFU,
            0xFF7F7FFFU,
        ];
        float[][] sources = Rotations(cases, Vector512<float>.Count);
        ushort[][] expected = new ushort[cases.Length][];
        ushort[][] wide = SentinelBuffers(cases.Length, Vector512<float>.Count + 1);
        ushort[][] portable = SentinelBuffers(cases.Length, Vector<float>.Count + 1);
        for (int rotation = 0; rotation < cases.Length; rotation++)
        {
            expected[rotation] = Array.ConvertAll(sources[rotation], value =>
                BitConverter.BFloat16ToUInt16Bits(DataTypeOperations.ConvertScalarToBFloat16(value))
            );
        }

        // When: Wide and portable integer-register stores round the same source bits.
        for (int rotation = 0; rotation < cases.Length; rotation++)
        {
            SimdBFloat16Store.StoreWide(Vector512.Create(sources[rotation].AsSpan()), wide[rotation]);
            SimdBFloat16Store.StorePortable(new Vector<float>(sources[rotation]), portable[rotation]);
        }

        // Then: Every stored word matches the independent converter; adjacent memory survives.
        for (int rotation = 0; rotation < cases.Length; rotation++)
        {
            Assert.Equal(expected[rotation], wide[rotation][..^1]);
            Assert.Equal(expected[rotation][..Vector<float>.Count], portable[rotation][..^1]);
            Assert.Equal(ushort.MaxValue, wide[rotation][^1]);
            Assert.Equal(ushort.MaxValue, portable[rotation][^1]);
        }
    }

    /// <summary>Verifies the exact last finite values below each signed overflow midpoint.</summary>
    [Theory]
    [InlineData(0x7F7F7FFFU, 0x7F7F, Label = "positive_last_accepted")]
    [InlineData(0xFF7F7FFFU, 0xFF7F, Label = "negative_last_accepted")]
    public void ShouldAcceptLastFiniteWordWhenSourceIsBelowOverflowMidpoint(uint bits, int word)
    {
        // Given: Literal bit patterns pin the boundary independently of the scalar converter.
        float[] source = new float[Vector512<float>.Count];
        Array.Fill(source, BitConverter.UInt32BitsToSingle(bits));
        ushort[] wide = SentinelBuffers(1, source.Length + 1)[0];
        ushort[] portable = SentinelBuffers(1, Vector<float>.Count + 1)[0];

        // When: Both register widths store the greatest accepted source magnitude.
        SimdBFloat16Store.StoreWide(Vector512.Create(source.AsSpan()), wide);
        SimdBFloat16Store.StorePortable(new Vector<float>(source), portable);

        // Then: Every finite word has the literal expected bits and the guards remain untouched.
        Assert.All(wide[..^1], value => Assert.Equal((ushort)word, value));
        Assert.All(portable[..^1], value => Assert.Equal((ushort)word, value));
        Assert.Equal(ushort.MaxValue, wide[^1]);
        Assert.Equal(ushort.MaxValue, portable[^1]);
    }

    /// <summary>Verifies strict rejection includes source nonfinite and finite rounding overflow.</summary>
    [Theory]
    [InlineData(0x7F800000U, Label = "positive_infinity")]
    [InlineData(0xFF800000U, Label = "negative_infinity")]
    [InlineData(0x7FC00001U, Label = "quiet_nan")]
    [InlineData(0x7F800001U, Label = "signaling_nan")]
    [InlineData(0xFFC01234U, Label = "negative_nan")]
    [InlineData(0x7F7FFFFFU, Label = "positive_rounding_overflow")]
    [InlineData(0xFF7FFFFFU, Label = "negative_rounding_overflow")]
    [InlineData(0x7F7F8000U, Label = "positive_overflow_midpoint")]
    [InlineData(0xFF7F8000U, Label = "negative_overflow_midpoint")]
    public void ShouldRejectNonfiniteResultWhenVectorStoreReceivesInvalidLane(uint bits)
    {
        // Given: Each invalid lane is surrounded by finite neighbors; FFFF cannot be a finite output.
        float[][] sources = InvalidLanePlacements(bits, Vector512<float>.Count);
        float[][] fallbacks = InvalidLanePlacements(bits, Vector<float>.Count);
        ushort[][] wide = SentinelBuffers(sources.Length, sources.Length + 1);
        ushort[][] portable = SentinelBuffers(fallbacks.Length, fallbacks.Length + 1);
        Exception?[] wideFailures = new Exception?[sources.Length];
        Exception?[] portableFailures = new Exception?[fallbacks.Length];

        // When: Each width attempts the declared finite-only store.
        for (int lane = 0; lane < sources.Length; lane++)
        {
            int position = lane;
            wideFailures[lane] = Record.Exception(() =>
                SimdBFloat16Store.StoreWide(Vector512.Create(sources[position].AsSpan()), wide[position])
            );
        }

        for (int lane = 0; lane < fallbacks.Length; lane++)
        {
            int position = lane;
            portableFailures[lane] = Record.Exception(() =>
                SimdBFloat16Store.StorePortable(new Vector<float>(fallbacks[position]), portable[position])
            );
        }

        // Then: The typed failure survives, and neither destination is partially written.
        Assert.All(wideFailures, failure =>
            Assert.Equal(KernelException.NonFinite, Assert.IsType<KernelException>(failure).Code)
        );
        Assert.All(portableFailures, failure =>
            Assert.Equal(KernelException.NonFinite, Assert.IsType<KernelException>(failure).Code)
        );
        Assert.All(wide, buffer => Assert.All(buffer, value => Assert.Equal(ushort.MaxValue, value)));
        Assert.All(portable, buffer => Assert.All(buffer, value => Assert.Equal(ushort.MaxValue, value)));
    }

    /// <summary>Verifies register widening keeps stored BF16 subnormals and zeros exactly.</summary>
    [Fact]
    public void ShouldPreserveStoredBitsWhenBFloat16VectorIsLoaded()
    {
        // Given: BF16 values span signed zeros, subnormals, normals, and finite extremes.
        ushort[] cases = [0, 0x8000, 1, 0x8001, 0x007F, 0x0080, 0x3F81, 0xBF81, 0x7F7F, 0xFF7F];
        BFloat16[] source = new BFloat16[SimdExecution.LaneCount];
        for (int lane = 0; lane < source.Length; lane++)
        {
            source[lane] = BitConverter.UInt16BitsToBFloat16(cases[lane % cases.Length]);
        }

        // When: The selected register route widens the stored words directly.
        SimdFloatVector actual = SimdFloatingStorage<BFloat16>.LoadVector(source);

        // Then: No converter flushes a subnormal or changes the sign of zero.
        for (int lane = 0; lane < source.Length; lane++)
        {
            Assert.Equal((uint)cases[lane % cases.Length] << 16, BitConverter.SingleToUInt32Bits(actual[lane]));
        }
    }

    /// <summary>Verifies scalar tails keep the same rounding as vector parameter round-in.</summary>
    [Fact]
    public void ShouldKeepTailAndVectorWordsEqualWhenPrimaryParameterIsRounded()
    {
        // Given: The same odd tie appears in full registers and the scalar tail.
        float[] values = new float[(2 * SimdExecution.LaneCount) + 3];
        Array.Fill(values, BitConverter.UInt32BitsToSingle(0xBF818000U));
        FloatTensor primary = FloatTensor.Create(
            values,
            new Kamerton.Contracts.Semantics.TensorShape([checked((ulong)values.Length)])
        );

        // When: Parameter round-in uses both vector stores and scalar tail stores.
        FloatTensor<BFloat16> result = DTypeKernel.FromPrimary<BFloat16>(primary);

        // Then: Every result rounds to the same even BF16 word, without mutating primary state.
        Assert.All(result.Values.ToArray(), value =>
            Assert.Equal((ushort)0xBF82, BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.Equal(values, primary.Values.ToArray());
    }

    private static float[][] Rotations(uint[] cases, int lanes)
    {
        float[][] sources = new float[cases.Length][];
        for (int rotation = 0; rotation < cases.Length; rotation++)
        {
            sources[rotation] = new float[lanes];
            for (int lane = 0; lane < lanes; lane++)
            {
                sources[rotation][lane] = BitConverter.UInt32BitsToSingle(cases[(rotation + lane) % cases.Length]);
            }
        }

        return sources;
    }

    private static float[][] InvalidLanePlacements(uint bits, int lanes)
    {
        float[][] sources = new float[lanes][];
        for (int lane = 0; lane < lanes; lane++)
        {
            sources[lane] = new float[lanes];
            Array.Fill(sources[lane], 0.125F);
            sources[lane][lane] = BitConverter.UInt32BitsToSingle(bits);
        }

        return sources;
    }

    private static ushort[][] SentinelBuffers(int count, int length)
    {
        ushort[][] buffers = new ushort[count][];
        for (int index = 0; index < count; index++)
        {
            buffers[index] = new ushort[length];
            Array.Fill(buffers[index], ushort.MaxValue);
        }

        return buffers;
    }
}
