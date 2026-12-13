using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Matrix;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.Matrix;

/// <summary>Verifies the bias-free GRAPH-001 matrix derivative and storage boundaries.</summary>
public sealed class WhenMatrixBackwardExecutes
{
    /// <summary>Verifies both gradients directly consume noncanonical logical views.</summary>
    [Fact]
    public void ShouldEvaluateFreshGradientsWhenInputsUseNoncanonicalViews()
    {
        // Given: Transposed, offset-contiguous, and strided views with compatible logical shapes.
        (TensorView input, TensorView weight, TensorView resultGradient) = NoncanonicalBinary32BackwardInputs();

        // When: Matrix backward evaluates every logical element without materialization.
        MatrixBackwardResult result = MatrixBackward.Execute(input, weight, resultGradient, Binary32Execution());

        // Then: Exact matrix derivatives and fresh two-way ownership are preserved.
        Assert.Equal([7F, 10F, 15F, 22F], result.InputGradient.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal([10F, 14F, 14F, 20F], result.WeightGradient.GetReadOnlyStorage<float>().ToArray());
        AssertFreshAndMutuallyNonaliasing(result, input, weight, resultGradient);
    }

    /// <summary>Verifies bf16 operands use fp32 reductions and an fp32 weight-gradient store.</summary>
    [Fact]
    public void ShouldAccumulateWeightGradientsInBinary32WhenInputsUseBFloat16()
    {
        // Given: A KAT that differs from per-add bf16 rounding for the weight reduction.
        TensorView input = BFloat16Bits([0x4014, 0xBFB7, 0xBF5C], 3, 1);
        TensorView weight = BFloat16Tensor([1F], 1, 1);
        TensorView resultGradient = BFloat16Bits([0xBDF7, 0xBE75, 0x3DE4], 3, 1);

        // When: Matrix backward executes under the bf16 conformance profile.
        MatrixBackwardResult result = MatrixBackward.Execute(input, weight, resultGradient, BFloat16Execution());

        // Then: Input gradients round to bf16 while the weight gradient remains fp32.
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
    }

    /// <summary>Verifies coupled matrix dimensions are checked before evaluation.</summary>
    [Fact]
    public void ShouldRejectDimensionsWhenMatrixShapesDiffer()
    {
        // Given: A result gradient whose output width differs from the weight output width.
        TensorView input = Binary32([1F, 2F], 1, 2);
        TensorView weight = Binary32([1F, 2F, 3F, 4F], 2, 2);
        TensorView resultGradient = Binary32([1F], 1, 1);

        // When: Matrix backward validates the complete shape relation.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            MatrixBackward.Execute(input, weight, resultGradient, Binary32Execution())
        );

        // Then: The stable dimension-mismatch identity is returned.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
    }

    /// <summary>Verifies rank errors remain distinct from dimension errors.</summary>
    [Fact]
    public void ShouldRejectRankWhenAnyMatrixInputHasWrongRank()
    {
        // Given: A rank-one input with otherwise representable storage.
        TensorView input = Binary32([1F, 2F], 2);
        TensorView weight = Binary32([1F, 2F, 3F, 4F], 2, 2);
        TensorView resultGradient = Binary32([1F, 2F], 1, 2);

        // When: Matrix backward validates input ranks.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            MatrixBackward.Execute(input, weight, resultGradient, Binary32Execution())
        );

        // Then: The stable rank-mismatch identity is returned.
        Assert.Equal(OperatorException.RankMismatch, error.Code);
    }

    /// <summary>Verifies resolved execution identity cannot silently substitute storage dtype.</summary>
    [Fact]
    public void ShouldRejectStorageWhenMatrixProfileNamesDifferentDType()
    {
        // Given: Binary32 operands paired with the bf16 execution profile.
        TensorView input = Binary32([1F], 1, 1);
        TensorView weight = Binary32([1F], 1, 1);
        TensorView resultGradient = Binary32([1F], 1, 1);

        // When: Matrix backward binds its monomorphic storage route.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            MatrixBackward.Execute(input, weight, resultGradient, BFloat16Execution())
        );

        // Then: Silent dtype substitution is refused.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }

    private static void AssertFreshAndMutuallyNonaliasing(MatrixBackwardResult result, params TensorView[] inputs)
    {
        Assert.All(inputs, input => Assert.NotEqual(input.StorageIdentity, result.InputGradient.StorageIdentity));
        Assert.All(inputs, input => Assert.NotEqual(input.StorageIdentity, result.WeightGradient.StorageIdentity));
        Assert.NotEqual(result.InputGradient.StorageIdentity, result.WeightGradient.StorageIdentity);
    }
}
