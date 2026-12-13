using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Kernels.RmsNorm;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.RmsNorm;

/// <summary>Verifies GRAPH-001 gain-only RMSNorm and its retained statistic.</summary>
public sealed class WhenRmsNormForwardExecutes
{
    /// <summary>Verifies the exact equation and fp32 retained inverse statistic.</summary>
    [Fact]
    public void ShouldNormalizeAndApplyGainWhenBinary32InputsMatch()
    {
        // Given: A row whose mean-square plus epsilon has the exact square root four.
        TensorView residual = Binary32([3F, 4F], 1, 2);
        TensorView scale = Binary32([2F, 0.5F], 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Gain-only RMSNorm executes with epsilon 3.5.
        RmsNormForwardResult result = RmsNormForward.Execute(residual, scale, 3.5, execution);

        // Then: The normalized activation and retained fp32 inverse are exact.
        Assert.Equal([1.5F, 0.5F], result.Normalized.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal([12.5F], result.MeanSquare.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal(ElementDType.Binary32, result.InverseRootMeanSquare.ElementDType);
        Assert.Equal([0.25F], result.InverseRootMeanSquare.GetReadOnlyStorage<float>().ToArray());
    }

    /// <summary>Verifies bf16 round-out does not narrow the retained statistic.</summary>
    [Fact]
    public void ShouldStoreOnlyTheActivationAsBFloat16WhenThatProfileIsResolved()
    {
        // Given: Exactly representable bf16 inputs and an exact fp32 RMS statistic.
        TensorView residual = BFloat16Tensor([3F, 4F], 1, 2);
        TensorView scale = BFloat16Tensor([1F, 1F], 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: RMSNorm executes through the bf16 compute-storage route.
        RmsNormForwardResult result = RmsNormForward.Execute(residual, scale, 3.5, execution);

        // Then: Activation bits are bf16 while the reverse statistic remains fp32.
        Assert.Equal(ElementDType.BFloat16, result.Normalized.ElementDType);
        Assert.Equal(
            [0x3F40, 0x3F80],
            result
                .Normalized.GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.Equal(0x4148_0000U, BitConverter.SingleToUInt32Bits(result.MeanSquare.GetReadOnlyStorage<float>()[0]));
        Assert.Equal(
            0x3E80_0000U,
            BitConverter.SingleToUInt32Bits(result.InverseRootMeanSquare.GetReadOnlyStorage<float>()[0])
        );
    }

    /// <summary>Verifies both retained statistics preserve values that bf16 would change.</summary>
    [Fact]
    public void ShouldKeepNativeStatisticsWhenBFloat16InputsNeedMorePrecision()
    {
        // Given: Exact bf16 inputs whose mean-square and inverse are not bf16-exact.
        TensorView residual = BFloat16Tensor([1.0078125F, 1F], 1, 2);
        TensorView scale = BFloat16Tensor([1F, 1F], 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);
        float expectedMeanSquare = ((1.0078125F * 1.0078125F) + 1F) / 2F;
        float expectedInverse = 1F / MathF.Sqrt(expectedMeanSquare + 0.25F);

        // When: The ordinary bf16 kernel retains its forward statistics.
        RmsNormForwardResult result = RmsNormForward.Execute(residual, scale, 0.25, execution);

        // Then: Only the activation is bf16; neither stored statistic has an early bf16 round.
        Assert.Equal(ElementDType.BFloat16, result.Normalized.ElementDType);
        Assert.Equal(ElementDType.Binary32, result.MeanSquare.ElementDType);
        Assert.Equal(ElementDType.Binary32, result.InverseRootMeanSquare.ElementDType);
        Assert.Equal(expectedMeanSquare, result.MeanSquare.GetReadOnlyStorage<float>()[0]);
        Assert.Equal(expectedInverse, result.InverseRootMeanSquare.GetReadOnlyStorage<float>()[0]);
        Assert.NotEqual(
            expectedMeanSquare,
            (float)BFloat16KernelStorage.Store(expectedMeanSquare, "counterfactual mean-square store")
        );
        Assert.NotEqual(
            expectedInverse,
            (float)BFloat16KernelStorage.Store(expectedInverse, "counterfactual inverse store")
        );
    }

    /// <summary>Verifies the scale-width relationship is checked before arithmetic.</summary>
    [Fact]
    public void ShouldRejectWhenScaleWidthDiffersFromResidualWidth()
    {
        // Given: A two-column residual paired with a one-element gain.
        TensorView residual = Binary32([1F, 2F], 1, 2);
        TensorView scale = Binary32([1F], 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: RMSNorm validates its complete shape relationship.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            RmsNormForward.Execute(residual, scale, 1e-6, execution)
        );

        // Then: The stable shape-mismatch code identifies the refusal.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
    }

    /// <summary>Verifies a valid binary64 epsilon is never silently rounded to zero.</summary>
    [Fact]
    public void ShouldRejectWhenPositiveEpsilonCannotBeRepresentedByTheFp32Route()
    {
        // Given: A positive binary64 epsilon below the smallest positive binary32 value.
        TensorView residual = Binary32([0F], 1, 1);
        TensorView scale = Binary32([1F], 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The fp32 operator route binds the scalar parameter.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            RmsNormForward.Execute(residual, scale, double.Epsilon, execution)
        );

        // Then: The route refuses instead of silently executing a zero epsilon.
        Assert.Equal(OperatorException.InvalidEpsilon, error.Code);
    }

    /// <summary>Verifies overflow in a derived statistic fails before any output is returned.</summary>
    [Fact]
    public void ShouldRefuseAtomicallyWhenRootArgumentBecomesNonFinite()
    {
        // Given: Finite terms whose fp32 mean-square plus epsilon overflows.
        TensorView residual = Binary32([1.5e19F], 1, 1);
        TensorView scale = Binary32([1F], 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: RMSNorm derives the root argument in fp32.
        void Normalize()
        {
            _ = RmsNormForward.Execute(residual, scale, 2.0e38, execution);
        }

        // Then: Ordinary execution refuses instead of publishing a zero-normalized result.
        Assert.Throws<NonFiniteException>(Normalize);
    }
}
