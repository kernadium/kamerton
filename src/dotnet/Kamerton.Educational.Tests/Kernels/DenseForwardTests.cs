using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Dense;
using Kamerton.Educational.Kernels.NumericKernel;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.Kernels;

/// <summary>Verifies the GRAPH-001 bias-bearing dense-forward operator.</summary>
public sealed class WhenDenseForwardExecutes
{
    /// <summary>Verifies [output,input] weight orientation and row-broadcast bias.</summary>
    [Fact]
    public void ShouldProjectAndBroadcastBiasWhenBinary32ShapesMatch()
    {
        // Given: Two input rows, an [output,input] weight, and one bias per output.
        TensorView input = Binary32([1F, 2F, 3F, 4F], 2, 2);
        TensorView weight = Binary32([1F, 2F, 3F, 4F, 5F, 6F], 3, 2);
        TensorView bias = Binary32([0.5F, -1F, 2F], 3);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The affine output head executes.
        DenseForwardResult result = DenseForward.Execute(input, weight, bias, execution);

        // Then: Weight orientation and unchanged row-broadcast bias are exact.
        Assert.Equal([5.5F, 10F, 19F, 11.5F, 24F, 41F], result.Result.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal(0, result.MaterializationRecordCount);
    }

    /// <summary>Verifies the completed affine output retains bf16 storage.</summary>
    [Fact]
    public void ShouldStoreAffineOutputWhenBFloat16ProfileIsResolved()
    {
        // Given: Bfloat16 operands whose biased outputs are exactly representable.
        TensorView input = BFloat16Tensor([1F, 2F], 1, 2);
        TensorView weight = BFloat16Tensor([1F, 2F, 3F, 4F], 2, 2);
        TensorView bias = BFloat16Tensor([0.5F, -1F], 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: The bfloat16 affine output head executes.
        DenseForwardResult result = DenseForward.Execute(input, weight, bias, execution);

        // Then: Output storage and exact bits remain bfloat16.
        Assert.Equal(ElementDType.BFloat16, result.Result.ElementDType);
        Assert.Equal(
            [0x40B0, 0x4120],
            result
                .Result.GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
    }

    /// <summary>Verifies the dot product stays wide until output bias has been added.</summary>
    [Fact]
    public void ShouldStoreOnlyFinalOutputWhenBFloat16BiasIsAdded()
    {
        // Given: Exact BF16 operands separating a pre-bias store from the single affine output store.
        TensorView input = BFloat16Bits([0x3E07], 1, 1);
        TensorView weight = BFloat16Bits([0x3E4D], 1, 1);
        TensorView bias = BFloat16Bits([0x3E8F], 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: The affine output head keeps the dot product wide through bias addition.
        DenseForwardResult result = DenseForward.Execute(input, weight, bias, execution);

        // Then: RNE(0.1318359375 * 0.2001953125 + 0.279296875) is 0x3E9D, not 0x3E9C.
        Assert.Equal(0x3E9D, BitConverter.BFloat16ToUInt16Bits(result.Result.GetReadOnlyStorage<BFloat16>()[0]));
        float narrowedDot = BFloat16KernelStorage.Load(
            BFloat16KernelStorage.Store(0.1318359375F * 0.2001953125F, "negative control dot"),
            "negative control dot"
        );
        Assert.Equal(
            0x3E9C,
            BitConverter.BFloat16ToUInt16Bits(
                BFloat16KernelStorage.Store(narrowedDot + 0.279296875F, "negative control output")
            )
        );
    }

    /// <summary>Verifies all shape relations are checked before affine evaluation.</summary>
    [Fact]
    public void ShouldRejectWhenBiasWidthDiffersFromWeightOutputWidth()
    {
        // Given: A valid input and weight paired with a short bias tensor.
        TensorView input = Binary32([1F, 2F], 1, 2);
        TensorView weight = Binary32([1F, 2F, 3F, 4F], 2, 2);
        TensorView bias = Binary32([0F], 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The dense operator validates its complete shape relation.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            DenseForward.Execute(input, weight, bias, execution)
        );

        // Then: The mismatch is rejected with the stable operator code.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
    }
}
