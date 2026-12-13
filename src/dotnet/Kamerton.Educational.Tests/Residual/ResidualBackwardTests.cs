using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Residual;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Residual;

/// <summary>Verifies GRAPH-001 residual-backward ownership and exact-copy semantics.</summary>
public sealed class WhenResidualBackwardExecutes
{
    /// <summary>Verifies a noncanonical gradient produces two fresh logical copies.</summary>
    [Fact]
    public void ShouldProduceFreshCopiesWhenInputIsStrided()
    {
        // Given: A supported strided next-residual-stream gradient.
        TensorView resultGradient = Binary32View([1F, -2F, 99F, 3F, 4F], [2, 2], [3, 1], 0, [0, 1], [0, 1]);

        // When: Residual backward duplicates the logical gradient for both graph edges.
        ResidualBackwardResult result = ResidualBackward.Execute(resultGradient, Binary32Execution());

        // Then: Both values are exact and all three storage identities differ.
        Assert.Equal(TensorViewClass.StridedNoncontiguous, resultGradient.ViewClass);
        Assert.Equal([1F, -2F, 3F, 4F], result.ResidualStreamGradient.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal([1F, -2F, 3F, 4F], result.DownProjectionGradient.GetReadOnlyStorage<float>().ToArray());
        Assert.NotEqual(resultGradient.StorageIdentity, result.ResidualStreamGradient.StorageIdentity);
        Assert.NotEqual(resultGradient.StorageIdentity, result.DownProjectionGradient.StorageIdentity);
        Assert.NotEqual(result.ResidualStreamGradient.StorageIdentity, result.DownProjectionGradient.StorageIdentity);
    }

    /// <summary>Verifies bf16 signed zero and subnormal payloads survive both fresh stores.</summary>
    [Fact]
    public void ShouldPreserveFiniteBFloat16BitsWhenProducingBothGradients()
    {
        // Given: Finite bf16 values including negative zero and the least positive subnormal.
        TensorView resultGradient = BFloat16Bits([0x8000, 0x0001, 0x3F80, 0xBF80], 2, 2);

        // When: Residual backward executes under the bf16 profile.
        ResidualBackwardResult result = ResidualBackward.Execute(resultGradient, BFloat16Execution());

        // Then: Both fresh result tensors retain every exact finite bf16 code.
        int[] expected = [0x8000, 0x0001, 0x3F80, 0xBF80];
        Assert.Equal(
            expected,
            result
                .ResidualStreamGradient.GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.Equal(
            expected,
            result
                .DownProjectionGradient.GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
    }

    /// <summary>Verifies residual backward accepts only rank-two graph gradients.</summary>
    [Fact]
    public void ShouldRejectWhenResultGradientHasWrongRank()
    {
        // Given: A rank-one result gradient.
        TensorView resultGradient = Binary32([1F, 2F], 2);

        // When: Residual backward validates its graph shape.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            ResidualBackward.Execute(resultGradient, Binary32Execution())
        );

        // Then: The stable rank-mismatch identity is returned.
        Assert.Equal(OperatorException.RankMismatch, error.Code);
    }

    /// <summary>Verifies profile and storage dtype cannot silently diverge.</summary>
    [Fact]
    public void ShouldRejectWhenResidualStorageDiffersFromResolvedProfile()
    {
        // Given: A binary32 gradient paired with the bf16 execution profile.
        TensorView resultGradient = Binary32([1F], 1, 1);

        // When: Residual backward binds its monomorphic storage route.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            ResidualBackward.Execute(resultGradient, BFloat16Execution())
        );

        // Then: Silent dtype substitution is refused.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }

    /// <summary>Verifies nonfinite input fails before either result becomes observable.</summary>
    [Fact]
    public void ShouldRefuseAtomicallyWhenResultGradientIsNonFinite()
    {
        // Given: One nonfinite value in an otherwise admitted binary32 view.
        TensorView resultGradient = Binary32([1F, float.PositiveInfinity], 1, 2);

        // When: Residual backward reaches the strict numeric boundary.
        void Differentiate()
        {
            _ = ResidualBackward.Execute(resultGradient, Binary32Execution());
        }

        // Then: No partially populated result object is returned.
        Assert.Throws<NonFiniteException>(Differentiate);
    }
}
