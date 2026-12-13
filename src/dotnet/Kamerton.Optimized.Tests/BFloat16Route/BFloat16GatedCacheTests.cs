using System;
using System.Numerics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using static Kamerton.Optimized.Tests.BFloat16Route.BFloat16GraphTestContext;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;

namespace Kamerton.Optimized.Tests.BFloat16Route;

/// <summary>Verifies compound SwiGLU uses raw gates and its own forward authority.</summary>
public sealed class BFloat16GatedCacheTests
{
    /// <summary>Verifies the typed dispatch seam retains one final gate-gradient store.</summary>
    [Theory]
    [InlineData(
        0,
        0.953125F,
        -1.5390625F,
        -0.71875F,
        0xBEFD_0000U,
        0x3F81_0000U,
        0x3F82_0000U,
        Label = "positive_scalar"
    )]
    [InlineData(
        1,
        0.953125F,
        -1.5390625F,
        -0.71875F,
        0xBEFD_0000U,
        0x3F81_0000U,
        0x3F82_0000U,
        Label = "positive_vector_tail"
    )]
    [InlineData(
        0,
        -4.0F,
        -3.9375F,
        -3.6875F,
        0x3E88_0000U,
        0xBF44_0000U,
        0xBF43_0000U,
        Label = "rust_cubecl_negative_scalar"
    )]
    [InlineData(
        1,
        -4.0F,
        -3.9375F,
        -3.6875F,
        0x3E88_0000U,
        0xBF44_0000U,
        0xBF43_0000U,
        Label = "rust_cubecl_negative_vector_tail"
    )]
    public void ShouldRoundOnceWhenRawGateCacheIsConsumed(
        int vectorCount,
        float gate,
        float up,
        float upstream,
        uint expectedUpBits,
        uint expectedBits,
        uint twiceRoundedBits
    )
    {
        // Given: Exact BF16 operands retained directly by the actual SwiGLU dispatch seam.
        OptimizedKernelSet<BFloat16> kernels = new(BFloat16GraphTestContext.Configuration());
        KernelExecutionScope scope = Scope();
        int width = (vectorCount * SimdExecution.LaneCount) + 1;
        KernelForwardExecution<FloatTensor<BFloat16>, SwiGluForwardCache<BFloat16>> swiGlu = kernels.SwiGluForward(
            FilledView(up, width),
            FilledView(gate, width),
            scope
        );

        // When: Reverse evaluates the compound derivatives without a stored dSiLU intermediate.
        KernelExecution<SwiGluBackwardResult<BFloat16>> reverse = kernels.SwiGluBackward(
            swiGlu.Cache,
            FilledView(upstream, width),
            scope
        );

        // Then: One final store matches the independent KAT; the narrowed upstream*up gives a different gate bit.
        Assert.All(reverse.Value.UpProjectionGradient.Values.ToArray(), value =>
            Assert.Equal(expectedUpBits >> 16, (uint)BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.All(reverse.Value.GateGradient.Values.ToArray(), value =>
            Assert.Equal(expectedBits >> 16, (uint)BitConverter.BFloat16ToUInt16Bits(value))
        );
        FloatTensor<BFloat16> twiceRounded = SiluKernel.Backward(
            swiGlu.Cache.GateProjection,
            FilledView(upstream * up, width).BindDirect<BFloat16>("narrowed product")
        );
        Assert.All(twiceRounded.Values.ToArray(), value =>
            Assert.Equal(twiceRoundedBits >> 16, (uint)BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.NotEqual(twiceRoundedBits, expectedBits);
        Assert.Single(reverse.Receipts);
        Assert.Equal("swiglu_backward", reverse.Receipts[0].OperationId);
        Assert.Equal(swiGlu.Cache.Sequence, reverse.Receipts[0].CacheSequence);
    }

    /// <summary>Verifies raw-gate cache authority binds both kernel owner and exact scope.</summary>
    [Theory]
    [InlineData(false, Label = "different_batch_scope")]
    [InlineData(true, Label = "foreign_kernel_set")]
    public void ShouldRefuseWhenRawGateCacheHasDifferentAuthority(bool foreignOwner)
    {
        // Given: An owned compound cache and a different kernel owner or batch scope.
        OptimizedKernelSet<BFloat16> kernels = new(BFloat16GraphTestContext.Configuration());
        OptimizedKernelSet<BFloat16> other = foreignOwner ? new(BFloat16GraphTestContext.Configuration()) : kernels;
        KernelExecutionScope scope = Scope();
        KernelForwardExecution<FloatTensor<BFloat16>, SwiGluForwardCache<BFloat16>> swiGlu = kernels.SwiGluForward(
            View([0.5F], 1, 1),
            View([0.25F], 1, 1),
            scope
        );
        KernelExecutionScope otherScope = foreignOwner ? scope : Scope("another_batch");

        // When: Backward receives the cache under the unrelated authority.
        KernelException error = Assert.Throws<KernelException>(() =>
            other.SwiGluBackward(swiGlu.Cache, View([0.5F], 1, 1), otherScope)
        );

        // Then: The mismatch refuses before publishing either gradient.
        Assert.Equal(KernelException.StaleOrMissingCache, error.Code);
    }

    /// <summary>Verifies vector lanes and scalar tails avoid a separately rounded SiLU activation.</summary>
    [Theory]
    [InlineData(0, 3.0F, -4.0F, 0xBE5D_0000U, 0xBE5C_0000U, Label = "negative_scalar")]
    [InlineData(1, 3.0F, -4.0F, 0xBE5D_0000U, 0xBE5C_0000U, Label = "negative_vector_tail")]
    [InlineData(0, 1.0078125F, 1.0F, 0x3F3D_0000U, 0x3F3C_0000U, Label = "positive_scalar")]
    [InlineData(1, 1.0078125F, 1.0F, 0x3F3D_0000U, 0x3F3C_0000U, Label = "positive_vector_tail")]
    public void ShouldStoreOnlyCompoundOutputWhenRawGateIsNotExactInBFloat16(
        int vectorCount,
        float up,
        float gate,
        uint expectedBits,
        uint twoStoreBits
    )
    {
        // Given: A raw-gate discriminator spanning the selected vector body and tail.
        int width = (vectorCount * SimdExecution.LaneCount) + 1;
        float[] upValues = new float[width];
        float[] gateValues = new float[width];
        Array.Fill(upValues, up);
        Array.Fill(gateValues, gate);
        OptimizedKernelSet<BFloat16> kernels = new(BFloat16GraphTestContext.Configuration());

        // When: The ordinary compound forward retains the raw gate allocation.
        TensorViewBinding gateView = View(gateValues, 1, checked((ulong)width));
        KernelForwardExecution<FloatTensor<BFloat16>, SwiGluForwardCache<BFloat16>> forward = kernels.SwiGluForward(
            View(upValues, 1, checked((ulong)width)),
            gateView,
            Scope()
        );

        // Then: Every stored value matches one rounding, including the tail; the old stored-SiLU code differs.
        Assert.All(forward.Value.Values.ToArray(), value =>
            Assert.Equal(expectedBits >> 16, (uint)BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.NotEqual(twoStoreBits, expectedBits);
        FloatTensor<BFloat16> storedSilu = SiluKernel.Forward(forward.Cache.GateProjection);
        BFloat16 twoStore = Kamerton.DataTypes.DataTypeOperations.ConvertScalarToBFloat16(
            up * float.CreateChecked(storedSilu.Values[0])
        );
        Assert.Equal(twoStoreBits >> 16, (uint)BitConverter.BFloat16ToUInt16Bits(twoStore));
        Assert.Same(
            gateView.BindDirect<BFloat16>("raw gate").StorageIdentity,
            forward.Cache.GateProjection.StorageIdentity
        );
    }

    private static TensorViewBinding FilledView(float value, int width)
    {
        float[] values = new float[width];
        Array.Fill(values, value);
        return View(values, 1, checked((ulong)width));
    }
}
