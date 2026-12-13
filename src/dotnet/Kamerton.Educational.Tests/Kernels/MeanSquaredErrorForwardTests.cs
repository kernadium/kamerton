using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.MeanSquaredError;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Kernels;

/// <summary>Verifies the GRAPH-001 all-element mean-squared-error forward contract.</summary>
public sealed class WhenMeanSquaredErrorForwardExecutes
{
    /// <summary>A later failing row cannot expose the privately accumulated diagnostic vector.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-late-overflow")]
    [InlineData(true, Label = "bf16-late-overflow")]
    public void ShouldReturnNoLossesWhenALaterSelectedRowOverflows(bool bfloat16)
    {
        // Given: One valid row followed by a finite value whose square overflows FP32.
        float[] values = [1F, 1F, MathF.ScaleB(1F, 100), 0F];
        TensorView prediction = bfloat16 ? BFloat16Tensor(values, 2, 2) : Binary32(values, 2, 2);
        TensorView target = bfloat16 ? BFloat16Tensor(new float[4], 2, 2) : Binary32(new float[4], 2, 2);
        ValidatedExecutionConfiguration execution = new(
            bfloat16 ? EducationalExecutionProfile.Bfloat16Conformance : EducationalExecutionProfile.Fp32Diagnostic
        );
        // When: The operation is invoked with the prepared inputs.
        // Then: Strict failure returns neither the scalar nor a partially filled row-loss vector.
        Assert.Throws<NonFiniteException>(() =>
            MeanSquaredErrorForward.ExecuteWithDiagnostics(prediction, target, execution, capturePerSampleLosses: true)
        );
    }

    /// <summary>
    /// Diagnostic row stores never replace the original all-element reduction, even when their rounded mean differs.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-row-store-separation")]
    [InlineData(true, Label = "bf16-row-store-separation")]
    public void ShouldPreserveScalarBitsWhenPerSampleLossesAreRetained(bool bfloat16)
    {
        // Given: After 8192 squared, each subsequent one is lost in the original FP32 all-element sum.
        float[] values = [8192F, 0F, 0F, 0F, 0F, 0F, 0F, 0F, 1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F];
        TensorView prediction = bfloat16 ? BFloat16Tensor(values, 2, 8) : Binary32(values, 2, 8);
        TensorView target = bfloat16 ? BFloat16Tensor(new float[16], 2, 8) : Binary32(new float[16], 2, 8);
        ValidatedExecutionConfiguration execution = new(
            bfloat16 ? EducationalExecutionProfile.Bfloat16Conformance : EducationalExecutionProfile.Fp32Diagnostic
        );

        // When: Both calls execute the same loop, but only one retains separate row means.
        (TensorView ordinary, TensorView? absent) = MeanSquaredErrorForward.ExecuteWithDiagnostics(
            prediction,
            target,
            execution,
            capturePerSampleLosses: false
        );
        (TensorView captured, TensorView? losses) = MeanSquaredErrorForward.ExecuteWithDiagnostics(
            prediction,
            target,
            execution,
            capturePerSampleLosses: true
        );

        // Then: Original scalar 2^22 is unchanged; averaging the diagnostic rows would instead give 2^22 + 0.5.
        Assert.Null(absent);
        TensorView rows = Assert.IsType<TensorView>(losses);
        Assert.Equal(ElementDType.Binary32, rows.ElementDType);
        Assert.Equal(new TensorShape([2]), rows.Shape);
        Assert.Equal([8388608F, 1F], rows.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal(4194304F, captured.GetReadOnlyStorage<float>()[0]);
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(ordinary.GetReadOnlyStorage<float>()[0]),
            BitConverter.SingleToUInt32Bits(captured.GetReadOnlyStorage<float>()[0])
        );
        Assert.Equal(4194304.5F, (rows.GetReadOnlyStorage<float>()[0] + rows.GetReadOnlyStorage<float>()[1]) / 2F);
    }

    /// <summary>Verifies every prediction element participates in the mean.</summary>
    [Fact]
    public void ShouldReturnTheAllElementMeanWhenBinary32InputsMatch()
    {
        // Given: Four errors whose squared sum is nine.
        TensorView prediction = Binary32([1F, 3F, -1F, 1F], 2, 2);
        TensorView target = Binary32([0F, 1F, 1F, 1F], 2, 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Mean-squared error reduces all four logical elements.
        TensorView loss = MeanSquaredErrorForward.Execute(prediction, target, execution);

        // Then: The result is a fresh rank-zero fp32 scalar containing nine quarters.
        Assert.Equal(0, loss.Shape.Rank);
        Assert.Equal(ElementDType.Binary32, loss.ElementDType);
        Assert.Equal(2.25F, loss.GetReadOnlyStorage<float>()[0]);
        Assert.NotEqual(prediction.StorageIdentity, loss.StorageIdentity);
        Assert.NotEqual(target.StorageIdentity, loss.StorageIdentity);
    }

    /// <summary>Verifies input storage dtype never narrows the loss scalar.</summary>
    [Fact]
    public void ShouldReturnAnFp32ScalarWhenTheComputeProfileIsBFloat16()
    {
        // Given: Exactly representable bf16 values with squared errors one and four.
        TensorView prediction = BFloat16Tensor([1F, 3F], 1, 2);
        TensorView target = BFloat16Tensor([0F, 1F], 1, 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: The bf16 route evaluates the loss with an fp32-or-wider reduction.
        TensorView loss = MeanSquaredErrorForward.Execute(prediction, target, execution);

        // Then: The mean is stored once as a new fp32 scalar.
        Assert.Equal(ElementDType.Binary32, loss.ElementDType);
        Assert.Equal(2.5F, loss.GetReadOnlyStorage<float>()[0]);
    }

    /// <summary>Verifies logical addressing is honored for admitted nonzero-offset views.</summary>
    [Fact]
    public void ShouldUseLogicalElementsWhenThePredictionHasAnOffsetLayout()
    {
        // Given: The prediction begins after one unrelated storage element.
        TensorView prediction = TensorView.Admit(
            [99F, 1F, 3F],
            new TensorShape([2]),
            [1UL],
            1,
            3,
            [0],
            new NormalizedLayoutTransform([0], [1UL]),
            ElementDType.Binary32
        );
        TensorView target = Binary32([0F, 1F], 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The operator walks the TensorView logical index space.
        TensorView loss = MeanSquaredErrorForward.Execute(prediction, target, execution);

        // Then: The unrelated prefix is ignored and the two logical errors are averaged.
        Assert.Equal(2.5F, loss.GetReadOnlyStorage<float>()[0]);
        Assert.Equal(TensorViewClass.OffsetContiguous, prediction.ViewClass);
    }

    /// <summary>Verifies unequal logical shapes fail with the ARCH-001 identity.</summary>
    [Fact]
    public void ShouldRejectWhenPredictionAndTargetShapesDiffer()
    {
        // Given: Equal element counts arranged into different logical shapes.
        TensorView prediction = Binary32([1F, 2F], 1, 2);
        TensorView target = Binary32([1F, 2F], 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Shape validation precedes numerical evaluation.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            MeanSquaredErrorForward.Execute(prediction, target, execution)
        );

        // Then: The exact shape-mismatch identity is reported.
        Assert.Equal(OperatorException.ShapeMismatch, error.Code);
    }

    /// <summary>Verifies finite inputs cannot produce a published non-finite loss.</summary>
    [Fact]
    public void ShouldRefuseAtomicallyWhenTheSquaredErrorOverflows()
    {
        // Given: Finite operands whose difference cannot remain finite in fp32.
        TensorView prediction = Binary32([float.MaxValue], 1);
        TensorView target = Binary32([-float.MaxValue], 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The strict numerical route computes the difference.
        void Evaluate()
        {
            _ = MeanSquaredErrorForward.Execute(prediction, target, execution);
        }

        // Then: No result is returned after the first non-finite intermediate.
        Assert.Throws<NonFiniteException>(Evaluate);
    }
}
