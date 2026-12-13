using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.MeanSquaredError;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Kernels;

/// <summary>Verifies the GRAPH-001 mean-squared-error prediction gradient.</summary>
public sealed class WhenMeanSquaredErrorBackwardExecutes
{
    /// <summary>Verifies the factor two, element denominator, and upstream chain factor.</summary>
    [Fact]
    public void ShouldApplyTheCompleteDerivativeWhenTheLossGradientIsNonunit()
    {
        // Given: Two errors and an upstream scalar of one half.
        TensorView prediction = Binary32([1F, 3F], 1, 2);
        TensorView target = Binary32([0F, 1F], 1, 2);
        TensorView lossGradient = Binary32Scalar(0.5F);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The prediction gradient is evaluated.
        TensorView result = MeanSquaredErrorBackward.Execute(prediction, target, lossGradient, execution);

        // Then: Two times error over two, followed by the upstream factor, is returned.
        Assert.Equal([0.5F, 1F], result.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal([1UL, 2UL], result.Shape.Dimensions.ToArray());
        Assert.NotEqual(prediction.StorageIdentity, result.StorageIdentity);
        Assert.NotEqual(target.StorageIdentity, result.StorageIdentity);
        Assert.NotEqual(lossGradient.StorageIdentity, result.StorageIdentity);
    }

    /// <summary>Verifies activation gradients round to the resolved compute dtype.</summary>
    [Fact]
    public void ShouldRoundThePredictionGradientWhenTheComputeProfileIsBFloat16()
    {
        // Given: Exact bf16 inputs whose gradients are one and two.
        TensorView prediction = BFloat16Tensor([1F, 3F], 1, 2);
        TensorView target = BFloat16Tensor([0F, 1F], 1, 2);
        TensorView lossGradient = Binary32Scalar(1F);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: The backward route stores the activation gradient.
        TensorView result = MeanSquaredErrorBackward.Execute(prediction, target, lossGradient, execution);

        // Then: The output is bf16 even though the upstream scalar remains fp32.
        Assert.Equal(ElementDType.BFloat16, result.ElementDType);
        Assert.Equal(
            [0x3F80, 0x4000],
            result
                .GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
    }

    /// <summary>Verifies the upstream derivative is exactly a rank-zero fp32 scalar.</summary>
    [Fact]
    public void ShouldRejectWhenTheLossGradientIsNotAnFp32Scalar()
    {
        // Given: Valid prediction operands and two invalid upstream representations.
        TensorView prediction = Binary32([1F], 1);
        TensorView target = Binary32([0F], 1);
        TensorView rankOneGradient = Binary32([1F], 1);
        TensorView bfloat16Gradient = BFloat16Tensor([1F]);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Each invalid upstream gradient is bound to the loss operator.
        OperatorException shapeError = Assert.Throws<OperatorException>(() =>
            MeanSquaredErrorBackward.Execute(prediction, target, rankOneGradient, execution)
        );
        OperatorException dtypeError = Assert.Throws<OperatorException>(() =>
            MeanSquaredErrorBackward.Execute(prediction, target, bfloat16Gradient, execution)
        );

        // Then: Shape and dtype failures remain distinct and stable.
        Assert.Equal(OperatorException.ShapeMismatch, shapeError.Code);
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, dtypeError.Code);
    }

    /// <summary>Verifies a non-finite upstream scalar fails before output publication.</summary>
    [Fact]
    public void ShouldRefuseAtomicallyWhenTheLossGradientIsNonFinite()
    {
        // Given: A valid prediction pair and a positive-infinity upstream scalar.
        TensorView prediction = Binary32([1F], 1);
        TensorView target = Binary32([0F], 1);
        TensorView lossGradient = Binary32Scalar(float.PositiveInfinity);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Strict backward evaluation reads the upstream scalar.
        void Differentiate()
        {
            _ = MeanSquaredErrorBackward.Execute(prediction, target, lossGradient, execution);
        }

        // Then: The non-finite value is refused atomically.
        Assert.Throws<NonFiniteException>(Differentiate);
    }
}
