using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Dense;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.Kernels;

/// <summary>Verifies GRAPH-001 dense-backward equations and gradient storage boundaries.</summary>
public sealed class WhenDenseBackwardExecutes
{
    /// <summary>Verifies all three gradients directly consume noncanonical logical views.</summary>
    [Fact]
    public void ShouldEvaluateFreshGradientsWhenInputsUseNoncanonicalViews()
    {
        // Given: Transposed, offset-contiguous, and strided views with compatible logical shapes.
        (TensorView input, TensorView weight, TensorView resultGradient) = NoncanonicalBinary32BackwardInputs();

        // When: Dense backward evaluates all logical elements without materialization.
        DenseBackwardResult result = DenseBackward.Execute(input, weight, resultGradient, Binary32Execution());

        // Then: Exact equations, view coverage, and three-way fresh ownership are preserved.
        Assert.Equal(TensorViewClass.TransposedOrPermutedZeroOffset, input.ViewClass);
        Assert.Equal(TensorViewClass.OffsetContiguous, weight.ViewClass);
        Assert.Equal(TensorViewClass.StridedNoncontiguous, resultGradient.ViewClass);
        Assert.Equal([7F, 10F, 15F, 22F], result.InputGradient.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal([10F, 14F, 14F, 20F], result.WeightGradient.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal([4F, 6F], result.BiasGradient.GetReadOnlyStorage<float>().ToArray());
        AssertFreshAndMutuallyNonaliasing(result, input, weight, resultGradient);
    }

    /// <summary>Verifies bf16 inputs use fp32 reductions and fp32 parameter-gradient stores.</summary>
    [Fact]
    public void ShouldAccumulateParameterGradientsInBinary32WhenInputsUseBFloat16()
    {
        // Given: A KAT that differs from per-add bf16 rounding for both parameter reductions.
        TensorView input = BFloat16Bits([0x4014, 0xBFB7, 0xBF5C], 3, 1);
        TensorView weight = BFloat16Tensor([1F], 1, 1);
        TensorView resultGradient = BFloat16Bits([0xBDF7, 0xBE75, 0x3DE4], 3, 1);

        // When: Dense backward executes under the bf16 conformance profile.
        DenseBackwardResult result = DenseBackward.Execute(input, weight, resultGradient, BFloat16Execution());

        // Then: Input gradients round to bf16 while parameter gradients retain fp32 sums.
        Assert.Equal(ElementDType.BFloat16, result.InputGradient.ElementDType);
        Assert.Equal(
            [0xBDF7, 0xBE75, 0x3DE4],
            result
                .InputGradient.GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.Equal(ElementDType.Binary32, result.WeightGradient.ElementDType);
        Assert.Equal(
            0xBD05_2800U,
            BitConverter.SingleToUInt32Bits(result.WeightGradient.GetReadOnlyStorage<float>()[0])
        );
        Assert.Equal(ElementDType.Binary32, result.BiasGradient.ElementDType);
        Assert.Equal(0xBE7E_8000U, BitConverter.SingleToUInt32Bits(result.BiasGradient.GetReadOnlyStorage<float>()[0]));
    }

    /// <summary>Verifies coupled dense dimensions are checked before evaluation.</summary>
    [Fact]
    public void ShouldRejectWhenDenseDimensionsDiffer()
    {
        // Given: A result gradient whose output width differs from the weight output width.
        TensorView input = Binary32([1F, 2F], 1, 2);
        TensorView weight = Binary32([1F, 2F, 3F, 4F], 2, 2);
        TensorView resultGradient = Binary32([1F], 1, 1);

        // When: Dense backward validates the complete shape relation.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            DenseBackward.Execute(input, weight, resultGradient, Binary32Execution())
        );

        // Then: The stable dimension-mismatch identity is returned.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
    }

    /// <summary>Verifies rank errors remain distinct from dimension errors.</summary>
    [Fact]
    public void ShouldRejectWhenAnyDenseInputHasWrongRank()
    {
        // Given: A rank-one input with otherwise representable storage.
        TensorView input = Binary32([1F, 2F], 2);
        TensorView weight = Binary32([1F, 2F, 3F, 4F], 2, 2);
        TensorView resultGradient = Binary32([1F, 2F], 1, 2);

        // When: Dense backward validates input ranks.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            DenseBackward.Execute(input, weight, resultGradient, Binary32Execution())
        );

        // Then: The stable rank-mismatch identity is returned.
        Assert.Equal(OperatorException.RankMismatch, error.Code);
    }

    /// <summary>Verifies resolved execution identity cannot silently substitute storage dtype.</summary>
    [Fact]
    public void ShouldRejectWhenDenseStorageDiffersFromResolvedProfile()
    {
        // Given: Binary32 operands paired with the bf16 execution profile.
        TensorView input = Binary32([1F], 1, 1);
        TensorView weight = Binary32([1F], 1, 1);
        TensorView resultGradient = Binary32([1F], 1, 1);

        // When: Dense backward binds its monomorphic storage route.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            DenseBackward.Execute(input, weight, resultGradient, BFloat16Execution())
        );

        // Then: Silent dtype substitution is refused.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }

    private static void AssertFreshAndMutuallyNonaliasing(DenseBackwardResult result, params TensorView[] inputs)
    {
        Assert.All(inputs, input => Assert.NotEqual(input.StorageIdentity, result.InputGradient.StorageIdentity));
        Assert.All(inputs, input => Assert.NotEqual(input.StorageIdentity, result.WeightGradient.StorageIdentity));
        Assert.All(inputs, input => Assert.NotEqual(input.StorageIdentity, result.BiasGradient.StorageIdentity));
        Assert.NotEqual(result.InputGradient.StorageIdentity, result.WeightGradient.StorageIdentity);
        Assert.NotEqual(result.InputGradient.StorageIdentity, result.BiasGradient.StorageIdentity);
        Assert.NotEqual(result.WeightGradient.StorageIdentity, result.BiasGradient.StorageIdentity);
    }
}
