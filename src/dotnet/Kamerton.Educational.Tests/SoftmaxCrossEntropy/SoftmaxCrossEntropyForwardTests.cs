using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Kernels.SoftmaxCrossEntropy;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.SoftmaxCrossEntropy;

/// <summary>Verifies stable GRAPH-001 softmax-cross-entropy forward evaluation.</summary>
public sealed class WhenSoftmaxCrossEntropyForwardExecutes
{
    /// <summary>
    /// Selected row retention remains private when a later finite row overflows its exponential argument.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-late-overflow")]
    [InlineData(true, Label = "bf16-late-overflow")]
    public void ShouldReturnNoCapturedRowsWhenALaterLogitDifferenceOverflows(bool bfloat16)
    {
        // Given: A valid equal-logit row before a second row whose stabilized difference overflows FP32.
        float offset = MathF.ScaleB(1F, 127);
        float[] values = [0F, 0F, offset, -offset];
        TensorView logits = bfloat16 ? BFloat16Tensor(values, 2, 2) : Binary32(values, 2, 2);
        TensorView target = Unsigned32([0U, 1U], 2);
        ValidatedExecutionConfiguration execution = new(
            bfloat16 ? EducationalExecutionProfile.Bfloat16Conformance : EducationalExecutionProfile.Fp32Diagnostic
        );
        // When: The operation is invoked with the prepared inputs.
        // Then: No loss/probabilities or partially filled row-loss vector is returned.
        Assert.Throws<NonFiniteException>(() =>
            SoftmaxCrossEntropyForward.Execute(logits, target, execution, capturePerSampleLosses: true)
        );
    }

    /// <summary>
    /// Retains the original stable row loss instead of cancelling log(2) against a large common offset.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-large-offset")]
    [InlineData(true, Label = "bf16-large-offset")]
    public void ShouldRetainPositiveRowLossesWhenEqualLogitsHaveLargeOffsets(bool bfloat16)
    {
        // Given: Equal two-class logits at ±2^64; adding log(2) to either maximum first would lose it.
        float offset = MathF.ScaleB(1F, 64);
        float[] values = [offset, offset, -offset, -offset];
        TensorView logits = bfloat16 ? BFloat16Tensor(values, 2, 2) : Binary32(values, 2, 2);
        TensorView target = Unsigned32([0U, 1U], 2);
        ValidatedExecutionConfiguration execution = new(
            bfloat16 ? EducationalExecutionProfile.Bfloat16Conformance : EducationalExecutionProfile.Fp32Diagnostic
        );

        // When: Only one invocation retains the existing original-loop row terms.
        SoftmaxCrossEntropyForwardResult ordinary = SoftmaxCrossEntropyForward.Execute(logits, target, execution);
        SoftmaxCrossEntropyForwardResult captured = SoftmaxCrossEntropyForward.Execute(
            logits,
            target,
            execution,
            capturePerSampleLosses: true
        );

        // Then: Both rows and the scalar are positive FP32 log(2), with no scalar/probability change or unselected
        // vector.
        Assert.Null(ordinary.PerSampleLosses);
        TensorView rows = Assert.IsType<TensorView>(captured.PerSampleLosses);
        Assert.Equal(ElementDType.Binary32, rows.ElementDType);
        Assert.Equal(new TensorShape([2]), rows.Shape);
        Assert.Equal(
            [0x3F317218U, 0x3F317218U],
            rows.GetReadOnlyStorage<float>().ToArray().Select(BitConverter.SingleToUInt32Bits)
        );
        Assert.Equal(0x3F317218U, BitConverter.SingleToUInt32Bits(captured.Loss.GetReadOnlyStorage<float>()[0]));
        TensorBitAssertions.Equal(ordinary.Loss, captured.Loss);
        TensorBitAssertions.Equal(ordinary.SoftmaxProbability, captured.SoftmaxProbability);
        Assert.NotEqual(rows.StorageIdentity, captured.Loss.StorageIdentity);
    }

    /// <summary>Verifies row maxima are subtracted before every exponential.</summary>
    [Fact]
    public void ShouldRemainFiniteWhenUnshiftedExponentialsWouldOverflow()
    {
        // Given: Large logits with the maximum class selected in each row.
        TensorView logits = Binary32([1000F, 999F, 998F, -1000F, -1001F, -999F], 2, 3);
        TensorView classIndex = Unsigned32([0U, 2U], 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Stable softmax and batch-mean cross entropy execute.
        SoftmaxCrossEntropyForwardResult result = SoftmaxCrossEntropyForward.Execute(logits, classIndex, execution);

        // Then: The finite loss and each row-normalized probability are correct.
        float loss = result.Loss.GetReadOnlyStorage<float>()[0];
        float[] probability = result.SoftmaxProbability.GetReadOnlyStorage<float>().ToArray();
        Assert.InRange(MathF.Abs(loss - 0.40760595F), 0F, 1e-6F);
        Assert.InRange(MathF.Abs(probability[0] - 0.66524094F), 0F, 1e-6F);
        Assert.InRange(MathF.Abs(probability[1] - 0.24472848F), 0F, 1e-6F);
        Assert.InRange(MathF.Abs(probability[2] - 0.09003057F), 0F, 1e-6F);
        Assert.InRange(MathF.Abs(probability[3] - 0.24472848F), 0F, 1e-6F);
        Assert.InRange(MathF.Abs(probability[4] - 0.09003057F), 0F, 1e-6F);
        Assert.InRange(MathF.Abs(probability[5] - 0.66524094F), 0F, 1e-6F);
        Assert.Equal(0, result.Loss.Shape.Rank);
        Assert.Equal(ElementDType.Binary32, result.Loss.ElementDType);
        Assert.NotEqual(result.Loss.StorageIdentity, result.SoftmaxProbability.StorageIdentity);
        Assert.NotEqual(logits.StorageIdentity, result.SoftmaxProbability.StorageIdentity);
    }

    /// <summary>Verifies non-half probabilities remain fp32 until the final bf16 gradient store.</summary>
    [Fact]
    public void ShouldKeepProbabilitiesFp32WhenLogitsUseBFloat16()
    {
        // Given: Exactly representable bf16 logits whose selected probability is not bf16-exact.
        TensorView logits = BFloat16Tensor([0F, -0.375F], 1, 2);
        TensorView classIndex = Unsigned32([0U], 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: The ordinary forward-to-backward composition executes through the bf16 profile.
        SoftmaxCrossEntropyForwardResult result = SoftmaxCrossEntropyForward.Execute(logits, classIndex, execution);
        TensorView gradient = SoftmaxCrossEntropyBackward.Execute(
            result.SoftmaxProbability,
            classIndex,
            Binary32([1.0F]),
            execution
        );

        // Then: Derived gradient round_bf16(softmax([0,-3/8])-onehot(0)) is BED1/3ED1, not BED0/3ED1.
        Assert.Equal(ElementDType.Binary32, result.SoftmaxProbability.ElementDType);
        float selectedProbability = result.SoftmaxProbability.GetReadOnlyStorage<float>()[0];
        Assert.NotEqual(
            selectedProbability,
            (float)BFloat16KernelStorage.Store(selectedProbability, "counterfactual early probability store")
        );
        Assert.Equal(ElementDType.BFloat16, gradient.ElementDType);
        Assert.Equal(
            [0xBED1, 0x3ED1],
            gradient
                .GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.Equal(ElementDType.Binary32, result.Loss.ElementDType);
        float expectedLoss = (float)Math.Log(1.0 + Math.Exp(-0.375));
        Assert.InRange(MathF.Abs(result.Loss.GetReadOnlyStorage<float>()[0] - expectedLoss), 0F, 1e-7F);
    }

    /// <summary>Verifies class-index bounds are checked before indexed logit access.</summary>
    [Fact]
    public void ShouldRejectWhenAClassIndexEqualsTheOutputWidth()
    {
        // Given: A two-class row whose target index is exactly two.
        TensorView logits = Binary32([1F, 2F], 1, 2);
        TensorView classIndex = Unsigned32([2U], 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The complete discrete target is validated.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            SoftmaxCrossEntropyForward.Execute(logits, classIndex, execution)
        );

        // Then: The exact class-range identity is returned.
        Assert.Equal(OperatorException.ClassIndexOutOfRange, error.Code);
    }

    /// <summary>Verifies the class-index tensor has exact uint32 dtype and batch length.</summary>
    [Fact]
    public void ShouldRejectWhenClassIndexDTypeOrLengthIsWrong()
    {
        // Given: Valid logits paired with an fp32 target and a two-row uint32 target.
        TensorView logits = Binary32([1F, 2F], 1, 2);
        TensorView wrongDtype = Binary32([0F], 1);
        TensorView wrongLength = Unsigned32([0U, 1U], 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Both invalid target contracts are attempted.
        OperatorException dtypeError = Assert.Throws<OperatorException>(() =>
            SoftmaxCrossEntropyForward.Execute(logits, wrongDtype, execution)
        );
        OperatorException dimensionError = Assert.Throws<OperatorException>(() =>
            SoftmaxCrossEntropyForward.Execute(logits, wrongLength, execution)
        );

        // Then: Dtype and dimension failures remain distinguishable.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, dtypeError.Code);
        Assert.Equal(OperatorException.DimensionMismatch, dimensionError.Code);
    }

    /// <summary>Verifies non-finite logits are refused before outputs become observable.</summary>
    [Fact]
    public void ShouldRefuseAtomicallyWhenAnyLogitIsNonFinite()
    {
        // Given: A correctly shaped logit tensor containing positive infinity.
        TensorView logits = Binary32([0F, float.PositiveInfinity], 1, 2);
        TensorView classIndex = Unsigned32([0U], 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Strict softmax loads that row.
        void Evaluate()
        {
            _ = SoftmaxCrossEntropyForward.Execute(logits, classIndex, execution);
        }

        // Then: Neither the loss nor probability tensor is published.
        Assert.Throws<NonFiniteException>(Evaluate);
    }

    /// <summary>
    /// Verifies four-column rows preserve tiny non-maximum tails through compensated binary32 log1p,
    /// retain tied maxima at 1.0F, and pin the non-maximum-first denominator summation order (1.0F + S_other).
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-three-or-more-columns")]
    [InlineData(true, Label = "bf16-three-or-more-columns")]
    public void ShouldPreserveBinary32Log1pPrecisionWhenThreeOrMoreColumnsExecute(bool bfloat16)
    {
        // Given: Three rows with 4 columns (all entries exact in both binary32 and BF16):
        // Row 0: dominant middle maximum with tiny non-maximum exponentials (exp(-18) + exp(-20) + exp(-22)) whose
        //        sum S_other < 2^-24 absorbs completely into 1.0F before MathF.Log, proving compensated log1p.
        // Row 1: tied maxima at columns 1 and 3 so only column 1 is excluded and column 3 still contributes 1.0F.
        // Row 2: [0, -17, -17, -17] where each individual exp(-17) (~4.14e-8) is < 0.5 ULP(1.0F) (~5.96e-8), so
        //        left-to-right (((1 + e) + e) + e) stays exactly 1.0F (p_0 == 1.0F), whereas summing S_other = 3*e
        //        (~1.24e-7 > 0.5 ULP(1.0F)) first yields Z = 1.0F + S_other > 1.0F and p_0 < 1.0F.
        float[] values = [-18.0F, 0.0F, -20.0F, -22.0F, -18.0F, 0.0F, -20.0F, 0.0F, 0.0F, -17.0F, -17.0F, -17.0F];
        TensorView logits = bfloat16 ? BFloat16Tensor(values, 3, 4) : Binary32(values, 3, 4);
        TensorView classIndex = Unsigned32([1U, 1U, 0U], 3);
        ValidatedExecutionConfiguration execution = new(
            bfloat16 ? EducationalExecutionProfile.Bfloat16Conformance : EducationalExecutionProfile.Fp32Diagnostic
        );

        // When: Forward executes with per-sample loss capture enabled.
        SoftmaxCrossEntropyForwardResult result = SoftmaxCrossEntropyForward.Execute(
            logits,
            classIndex,
            execution,
            capturePerSampleLosses: true
        );

        // Then: Worst-case error budget is <= 2 binary32 ULPs: up to ~1 ULP from MathF.Exp on the dominant term,
        // plus <= 1 ULP across the non-maximum float additions and compensated log1p evaluation.
        float[] perSample = Assert.IsType<TensorView>(result.PerSampleLosses).GetReadOnlyStorage<float>().ToArray();
        float naiveRow0NonMaximum = MathF.Exp(-18.0F) + MathF.Exp(-20.0F) + MathF.Exp(-22.0F);
        Assert.Equal(0.0F, MathF.Log(1.0F + naiveRow0NonMaximum));

        double row0NonMaximum64 = Math.Exp(-18.0) + Math.Exp(-20.0) + Math.Exp(-22.0);
        double expectedRow0Loss64 = Math.Log(1.0 + row0NonMaximum64);
        Assert.True(perSample[0] > 0.0F);
        AssertWithinUlps(perSample[0], expectedRow0Loss64, maximumUlps: 2);

        double row1NonMaximum64 = Math.Exp(-18.0) + Math.Exp(-20.0) + 1.0;
        double expectedRow1Loss64 = Math.Log(1.0 + row1NonMaximum64);
        AssertWithinUlps(perSample[1], expectedRow1Loss64, maximumUlps: 2);

        float singleRow2Tail = MathF.Exp(-17.0F);
        float naiveLeftToRightDenominator = (((1.0F + singleRow2Tail) + singleRow2Tail) + singleRow2Tail);
        Assert.Equal(1.0F, naiveLeftToRightDenominator);
        double row2NonMaximum64 = 3.0 * Math.Exp(-17.0);
        double expectedRow2Loss64 = Math.Log(1.0 + row2NonMaximum64);
        Assert.True(perSample[2] > 0.0F);
        AssertWithinUlps(perSample[2], expectedRow2Loss64, maximumUlps: 2);

        double expectedRow2MaxProbability64 = 1.0 / (1.0 + row2NonMaximum64);
        float[] probabilities = result.SoftmaxProbability.GetReadOnlyStorage<float>().ToArray();
        Assert.True(probabilities[(2 * 4) + 0] < 1.0F);
        AssertWithinUlps(probabilities[(2 * 4) + 0], expectedRow2MaxProbability64, maximumUlps: 2);
    }

    private static void AssertWithinUlps(float actual, double expectedBinary64, int maximumUlps)
    {
        float reference = (float)expectedBinary64;
        Assert.True(float.IsFinite(actual) && float.IsFinite(reference));
        int actualOrdered = OrderedSingleBits(actual);
        int referenceOrdered = OrderedSingleBits(reference);
        long ulpDistance = Math.Abs((long)actualOrdered - referenceOrdered);
        Assert.True(
            ulpDistance <= maximumUlps,
            $"Observed {actual:G9} differs from binary64 reference {reference:G9} by {ulpDistance} ULPs (limit {maximumUlps})."
        );
    }

    private static int OrderedSingleBits(float value)
    {
        int bits = BitConverter.SingleToInt32Bits(value);
        return bits < 0 ? int.MinValue - bits : bits;
    }

    private static TensorView Unsigned32(uint[] values, params ulong[] dimensions)
    {
        return TensorView.AdmitContiguous(values, new TensorShape(dimensions), ElementDType.Unsigned32);
    }
}
