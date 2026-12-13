using System;
using System.Numerics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Kernels.Silu;
using Kamerton.Educational.Kernels.SwiGlu;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.SwiGlu;

/// <summary>Verifies compound GRAPH-001 SwiGLU and its single declared output store.</summary>
public sealed class WhenSwiGluForwardExecutes
{
    /// <summary>Verifies the raw gate is evaluated internally without changing signed-zero products.</summary>
    [Fact]
    public void ShouldEvaluateRawGateWhenShapesMatch()
    {
        // Given: Exact up values and zero-valued gate inputs.
        TensorView up = Binary32([2F, -3F], 1, 2);
        TensorView gate = Binary32([0F, -0F], 1, 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: SwiGLU consumes the stored raw projections directly.
        TensorView gatedActivation = SwiGluForward.Execute(up, gate, execution);

        // Then: Only the fresh gated activation is published, with exact signed-zero products.
        float[] gated = gatedActivation.GetReadOnlyStorage<float>().ToArray();
        Assert.Equal(0x0000_0000U, BitConverter.SingleToUInt32Bits(gated[0]));
        Assert.Equal(0x0000_0000U, BitConverter.SingleToUInt32Bits(gated[1]));
        Assert.NotEqual(up.StorageIdentity, gatedActivation.StorageIdentity);
        Assert.NotEqual(gate.StorageIdentity, gatedActivation.StorageIdentity);
    }

    /// <summary>Pins both sigmoid branches where a separate SiLU store changes the gated result.</summary>
    [Theory]
    [InlineData(3F, -4F, 0xBE5D, 0xBE5C, Label = "negative-gate")]
    [InlineData(1.0078125F, 1F, 0x3F3D, 0x3F3C, Label = "positive-gate")]
    public void ShouldStoreOnlyGatedActivationWhenBFloat16ProfileIsResolved(
        float upValue,
        float gateValue,
        int expectedBits,
        int twiceRoundedBits
    )
    {
        // Given: Exact BF16 operands whose wide and prematurely narrowed SiLU products differ.
        TensorView up = BFloat16Tensor([upValue], 1, 1);
        TensorView gate = BFloat16Tensor([gateValue], 1, 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: The compound operation stores only its final product.
        TensorView gatedActivation = SwiGluForward.Execute(up, gate, execution);

        // Then: RNE(up * gate / (1 + exp(-gate))) differs from RNE(up * RNE(SiLU(gate))).
        // The negative row is about -0.21583452, while the narrowed path is -0.21533203.
        TensorView standaloneSilu = SiluForward.Execute(gate, execution);
        float narrowedSilu = BFloat16KernelStorage.Load(standaloneSilu.GetReadOnlyStorage<BFloat16>()[0], "test gate");
        BFloat16 twiceRounded = BFloat16KernelStorage.Store(upValue * narrowedSilu, "negative control");
        Assert.Equal(twiceRoundedBits, BitConverter.BFloat16ToUInt16Bits(twiceRounded));
        Assert.NotEqual(expectedBits, twiceRoundedBits);
        Assert.Equal(
            expectedBits,
            BitConverter.BFloat16ToUInt16Bits(gatedActivation.GetReadOnlyStorage<BFloat16>()[0])
        );
    }

    /// <summary>Verifies both projection shapes are checked before either branch executes.</summary>
    [Fact]
    public void ShouldRejectWhenProjectionShapesDiffer()
    {
        // Given: Up and gate projections with different intermediate widths.
        TensorView up = Binary32([1F, 2F], 1, 2);
        TensorView gate = Binary32([1F], 1, 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: SwiGLU validates the coupled branch shapes.
        OperatorException error = Assert.Throws<OperatorException>(() => SwiGluForward.Execute(up, gate, execution));

        // Then: The coupled-shape refusal is stable.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
    }
}
