using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Silu;
using Kamerton.Educational.Kernels.SwiGlu;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.SwiGlu;

/// <summary>Verifies GRAPH-001 SwiGLU-backward multiplication boundaries.</summary>
public sealed class WhenSwiGluBackwardExecutes
{
    /// <summary>Verifies both gradients directly consume noncanonical logical views.</summary>
    [Fact]
    public void ShouldEvaluateFreshGradientsWhenInputsUseNoncanonicalViews()
    {
        // Given: Transposed, offset-contiguous, and strided views with identical logical shapes.
        TensorView up = Binary32([2F, 4F, 3F, 5F], 2, 2).TransposeRankTwo();
        TensorView gateProjection = Binary32View([99F, 0F, 1000F, -1000F, 0F], [2, 2], [2, 1], 1, [0, 1], [0, 1]);
        TensorView resultGradient = Binary32View([1F, 2F, 99F, 3F, 4F], [2, 2], [3, 1], 0, [0, 1], [0, 1]);

        // When: SwiGLU backward walks all views in logical row-major order.
        SwiGluBackwardResult result = SwiGluBackward.Execute(up, gateProjection, resultGradient, Binary32Execution());

        // Then: Sigmoid is exactly one-half or a saturated endpoint; both direct gradients are exact.
        Assert.Equal(TensorViewClass.TransposedOrPermutedZeroOffset, up.ViewClass);
        Assert.Equal(TensorViewClass.OffsetContiguous, gateProjection.ViewClass);
        Assert.Equal(TensorViewClass.StridedNoncontiguous, resultGradient.ViewClass);
        Assert.Equal([0F, 2000F, -0F, 0F], result.UpProjectionGradient.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal([1F, 6F, 0F, 10F], result.GateGradient.GetReadOnlyStorage<float>().ToArray());
        AssertFreshAndMutuallyNonaliasing(result, up, gateProjection, resultGradient);
    }

    /// <summary>Verifies direct gate gradients never round an upstream-times-up intermediate to BF16.</summary>
    [Theory]
    [InlineData(-3.9375F, -4F, -3.6875F, 0x3E88, 0xBF44, 0xBF43, Label = "negative-gate")]
    [InlineData(-1.5390625F, 0.953125F, -0.71875F, 0xBEFD, 0x3F81, 0x3F82, Label = "positive-gate")]
    public void ShouldStoreOnlyDirectBranchGradientsWhenBFloat16ProfileIsResolved(
        float upValue,
        float gateValue,
        float gradient,
        int upBits,
        int gateBits,
        int twiceRoundedBits
    )
    {
        // Given: Existing graph discriminators with exact BF16 raw operands in both sigmoid branches.
        TensorView up = BFloat16Tensor([upValue], 1, 1);
        TensorView gateProjection = BFloat16Tensor([gateValue], 1, 1);
        TensorView resultGradient = BFloat16Tensor([gradient], 1, 1);

        // When: SwiGLU backward executes under the bf16 profile.
        SwiGluBackwardResult result = SwiGluBackward.Execute(up, gateProjection, resultGradient, BFloat16Execution());
        TensorView twiceRounded = SiluBackward.Execute(
            gateProjection,
            BFloat16Tensor([gradient * upValue], 1, 1),
            BFloat16Execution()
        );

        // Then: The negative row rounds -0.76466552 to BF44 (-0.765625); a BF16 product gives BF43.
        Assert.Equal(ElementDType.BFloat16, result.UpProjectionGradient.ElementDType);
        Assert.Equal(ElementDType.BFloat16, result.GateGradient.ElementDType);
        Assert.Equal(
            upBits,
            BitConverter.BFloat16ToUInt16Bits(result.UpProjectionGradient.GetReadOnlyStorage<BFloat16>()[0])
        );
        Assert.Equal(
            gateBits,
            BitConverter.BFloat16ToUInt16Bits(result.GateGradient.GetReadOnlyStorage<BFloat16>()[0])
        );
        Assert.Equal(
            twiceRoundedBits,
            BitConverter.BFloat16ToUInt16Bits(twiceRounded.GetReadOnlyStorage<BFloat16>()[0])
        );
        Assert.NotEqual(gateBits, twiceRoundedBits);
        AssertFreshAndMutuallyNonaliasing(result, up, gateProjection, resultGradient);
    }

    /// <summary>Verifies every coupled SwiGLU dimension must match.</summary>
    [Fact]
    public void ShouldRejectWhenSwiGluDimensionsDiffer()
    {
        // Given: A dimension mismatch that also disagrees with the bf16 profile's storage.
        TensorView up = Binary32([1F, 2F], 1, 2);
        TensorView gateProjection = Binary32([1F], 1, 1);
        TensorView resultGradient = Binary32([1F], 1, 1);

        // When: SwiGLU backward validates its complete shape relation.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            SwiGluBackward.Execute(up, gateProjection, resultGradient, BFloat16Execution())
        );

        // Then: The stable dimension-mismatch identity is returned.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
    }

    /// <summary>Verifies rank errors remain distinct from dimension errors.</summary>
    [Fact]
    public void ShouldRejectWhenAnySwiGluInputHasWrongRank()
    {
        // Given: A rank mismatch that also disagrees with the bf16 profile's storage.
        TensorView up = Binary32([1F], 1);
        TensorView gateProjection = Binary32([1F], 1, 1);
        TensorView resultGradient = Binary32([1F], 1, 1);

        // When: SwiGLU backward validates input ranks.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            SwiGluBackward.Execute(up, gateProjection, resultGradient, BFloat16Execution())
        );

        // Then: The stable rank-mismatch identity is returned.
        Assert.Equal(OperatorException.RankMismatch, error.Code);
    }

    /// <summary>Verifies profile and storage dtype cannot silently diverge.</summary>
    [Fact]
    public void ShouldRejectWhenSwiGluStorageDiffersFromResolvedProfile()
    {
        // Given: Binary32 inputs paired with the bf16 execution profile.
        TensorView up = Binary32([1F], 1, 1);
        TensorView gateProjection = Binary32([1F], 1, 1);
        TensorView resultGradient = Binary32([1F], 1, 1);

        // When: SwiGLU backward binds its monomorphic storage route.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            SwiGluBackward.Execute(up, gateProjection, resultGradient, BFloat16Execution())
        );

        // Then: Silent dtype substitution is refused.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }

    private static void AssertFreshAndMutuallyNonaliasing(SwiGluBackwardResult result, params TensorView[] inputs)
    {
        Assert.All(inputs, input =>
            Assert.NotEqual(input.StorageIdentity, result.UpProjectionGradient.StorageIdentity)
        );
        Assert.All(inputs, input => Assert.NotEqual(input.StorageIdentity, result.GateGradient.StorageIdentity));
        Assert.NotEqual(result.UpProjectionGradient.StorageIdentity, result.GateGradient.StorageIdentity);
    }
}
