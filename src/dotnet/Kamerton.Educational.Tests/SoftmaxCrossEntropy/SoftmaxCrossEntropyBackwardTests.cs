using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.SoftmaxCrossEntropy;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.SoftmaxCrossEntropy;

/// <summary>Verifies the GRAPH-001 softmax-cross-entropy logits gradient.</summary>
public sealed class WhenSoftmaxCrossEntropyBackwardExecutes
{
    /// <summary>Verifies batch-mean scaling, one-hot subtraction, and the upstream factor.</summary>
    [Fact]
    public void ShouldApplyTheCompleteDerivativeWhenTheLossGradientIsNonunit()
    {
        // Given: Two probability rows, their classes, and an upstream scalar of two.
        TensorView probability = Binary32([0.5F, 0.25F, 0.25F, 0.1F, 0.2F, 0.7F], 2, 3);
        TensorView classIndex = Unsigned32([0U, 2U], 2);
        TensorView lossGradient = Binary32Scalar(2F);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The cached probability is differentiated.
        TensorView result = SoftmaxCrossEntropyBackward.Execute(probability, classIndex, lossGradient, execution);

        // Then: Each row uses denominator two and the upstream factor exactly once.
        float[] actual = result.GetReadOnlyStorage<float>().ToArray();
        float[] expected = [-0.5F, 0.25F, 0.25F, 0.1F, 0.2F, -0.3F];
        for (int index = 0; index < actual.Length; index++)
        {
            Assert.InRange(MathF.Abs(actual[index] - expected[index]), 0F, 1e-7F);
        }

        Assert.NotEqual(probability.StorageIdentity, result.StorageIdentity);
        Assert.NotEqual(classIndex.StorageIdentity, result.StorageIdentity);
        Assert.NotEqual(lossGradient.StorageIdentity, result.StorageIdentity);
    }

    /// <summary>Verifies logits gradients round to bf16 compute storage.</summary>
    [Fact]
    public void ShouldRoundTheLogitsGradientWhenTheComputeProfileIsBFloat16()
    {
        // Given: One equal-probability fp32 cache row and class zero.
        TensorView probability = Binary32([0.5F, 0.5F], 1, 2);
        TensorView classIndex = Unsigned32([0U], 1);
        TensorView lossGradient = Binary32Scalar(1F);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: The backward route stores its logits gradient.
        TensorView result = SoftmaxCrossEntropyBackward.Execute(probability, classIndex, lossGradient, execution);

        // Then: Minus one-half and plus one-half are stored as exact bf16 values.
        Assert.Equal(ElementDType.BFloat16, result.ElementDType);
        Assert.Equal(
            [0xBF00, 0x3F00],
            result
                .GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
    }

    /// <summary>Isolates one-hot subtraction and batch division from forward probability computation.</summary>
    [Theory]
    [InlineData(1, 0xBED1, 0x3ED1, Label = "one-row")]
    [InlineData(2, 0xBE51, 0x3E51, Label = "two-row-batch-mean")]
    public void ShouldRoundOnlyTheFinalGradientWhenFp32ProbabilityIsNotBFloat16Exact(
        int batchSize,
        int selectedBits,
        int otherBits
    )
    {
        // Given: Hand-pinned fp32 probabilities for logits [0,-3/8]; p0 rounds to 0.59375 in bf16.
        float[] probabilities = new float[batchSize * 2];
        for (int row = 0; row < batchSize; row++)
        {
            probabilities[row * 2] = BitConverter.UInt32BitsToSingle(0x3F17_B900U);
            probabilities[(row * 2) + 1] = BitConverter.UInt32BitsToSingle(0x3ED0_8E02U);
        }

        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: Backward subtracts the selected-class one before batch division and the final store.
        TensorView result = SoftmaxCrossEntropyBackward.Execute(
            Binary32(probabilities, (ulong)batchSize, 2),
            Unsigned32(new uint[batchSize], (ulong)batchSize),
            Binary32Scalar(1.0F),
            execution
        );

        // Then: Exact bf16 outputs distinguish the correct path from a premature probability store.
        Assert.Equal(ElementDType.BFloat16, result.ElementDType);
        ReadOnlySpan<BFloat16> gradients = result.GetReadOnlyStorage<BFloat16>();
        for (int row = 0; row < batchSize; row++)
        {
            Assert.Equal(selectedBits, BitConverter.BFloat16ToUInt16Bits(gradients[row * 2]));
            Assert.Equal(otherBits, BitConverter.BFloat16ToUInt16Bits(gradients[(row * 2) + 1]));
        }
    }

    /// <summary>Refuses a prematurely rounded cache instead of silently accepting the lost precision.</summary>
    [Fact]
    public void ShouldRefuseWhenCachedProbabilitiesUseBFloat16()
    {
        // Given: A bf16 probability cache where the internal loss contract requires fp32.
        TensorView probability = BFloat16Tensor([0.5F, 0.5F], 1, 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: The bf16 output-gradient route is asked to consume that invalid cache.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            SoftmaxCrossEntropyBackward.Execute(probability, Unsigned32([0U], 1), Binary32Scalar(1.0F), execution)
        );

        // Then: Only the gradient output, not the probability input, follows the bf16 profile.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }

    /// <summary>Verifies every class index remains in range at reverse evaluation.</summary>
    [Fact]
    public void ShouldRejectWhenTheCachedClassIndexIsOutOfRange()
    {
        // Given: A two-class probability row with class index two.
        TensorView probability = Binary32([0.5F, 0.5F], 1, 2);
        TensorView classIndex = Unsigned32([2U], 1);
        TensorView lossGradient = Binary32Scalar(1F);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Backward validates the discrete cache input before subtraction.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            SoftmaxCrossEntropyBackward.Execute(probability, classIndex, lossGradient, execution)
        );

        // Then: The stable class-range identity is reported.
        Assert.Equal(OperatorException.ClassIndexOutOfRange, error.Code);
    }

    /// <summary>Verifies the loss gradient is a rank-zero fp32 scalar.</summary>
    [Fact]
    public void ShouldRejectWhenTheLossGradientRankOrDTypeIsWrong()
    {
        // Given: A valid probability row with two invalid upstream representations.
        TensorView probability = Binary32([0.5F, 0.5F], 1, 2);
        TensorView classIndex = Unsigned32([0U], 1);
        TensorView rankOneGradient = Binary32([1F], 1);
        TensorView bfloat16Gradient = BFloat16Tensor([1F]);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Each invalid upstream gradient is bound.
        OperatorException rankError = Assert.Throws<OperatorException>(() =>
            SoftmaxCrossEntropyBackward.Execute(probability, classIndex, rankOneGradient, execution)
        );
        OperatorException dtypeError = Assert.Throws<OperatorException>(() =>
            SoftmaxCrossEntropyBackward.Execute(probability, classIndex, bfloat16Gradient, execution)
        );

        // Then: Rank and dtype failures use their exact ARCH-001 identities.
        Assert.Equal(OperatorException.RankMismatch, rankError.Code);
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, dtypeError.Code);
    }

    /// <summary>Verifies cached non-finite probabilities cannot publish gradients.</summary>
    [Fact]
    public void ShouldRefuseAtomicallyWhenTheProbabilityIsNonFinite()
    {
        // Given: A correctly shaped cached probability containing a NaN.
        TensorView probability = Binary32([float.NaN, 0.5F], 1, 2);
        TensorView classIndex = Unsigned32([0U], 1);
        TensorView lossGradient = Binary32Scalar(1F);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Strict backward evaluation loads the cache.
        void Differentiate()
        {
            _ = SoftmaxCrossEntropyBackward.Execute(probability, classIndex, lossGradient, execution);
        }

        // Then: No logits-gradient tensor is returned.
        Assert.Throws<NonFiniteException>(Differentiate);
    }

    private static TensorView Unsigned32(uint[] values, params ulong[] dimensions)
    {
        return TensorView.AdmitContiguous(values, new TensorShape(dimensions), ElementDType.Unsigned32);
    }
}
