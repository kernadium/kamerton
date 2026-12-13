using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Silu;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.Silu;

/// <summary>Verifies branch-stable GRAPH-001 SiLU-backward evaluation.</summary>
public sealed class WhenSiluBackwardExecutes
{
    /// <summary>Verifies a rank-zero TensorShape is evaluated as one scalar element.</summary>
    [Fact]
    public void ShouldDifferentiateRankZeroScalarWhenShapeIsAdmitted()
    {
        // Given: A scalar zero gate and scalar result gradient two.
        TensorView gate = Binary32([0F]);
        TensorView resultGradient = Binary32([2F]);

        // When: SiLU backward evaluates the rank-zero shape.
        TensorView inputGradient = SiluBackward.Execute(gate, resultGradient, Binary32Execution());

        // Then: The scalar derivative is one and its output storage is fresh.
        Assert.Equal(0, inputGradient.Shape.Rank);
        Assert.Equal([1F], inputGradient.GetReadOnlyStorage<float>().ToArray());
        Assert.NotEqual(gate.StorageIdentity, inputGradient.StorageIdentity);
        Assert.NotEqual(resultGradient.StorageIdentity, inputGradient.StorageIdentity);
    }

    /// <summary>Verifies arbitrary logical views are evaluated without materialization.</summary>
    [Fact]
    public void ShouldDifferentiateEveryLogicalElementWhenViewsAreNoncanonical()
    {
        // Given: A transposed zero gate and a strided result-gradient view.
        TensorView gate = Binary32([0F, 0F, 0F, 0F], 2, 2).TransposeRankTwo();
        TensorView resultGradient = Binary32View([2F, 4F, 99F, 6F, 8F], [2, 2], [3, 1], 0, [0, 1], [0, 1]);

        // When: SiLU backward walks both views in logical row-major order.
        TensorView inputGradient = SiluBackward.Execute(gate, resultGradient, Binary32Execution());

        // Then: The half-gradient result and both noncanonical classifications are exact.
        Assert.Equal(TensorViewClass.TransposedOrPermutedZeroOffset, gate.ViewClass);
        Assert.Equal(TensorViewClass.StridedNoncontiguous, resultGradient.ViewClass);
        Assert.Equal([1F, 2F, 3F, 4F], inputGradient.GetReadOnlyStorage<float>().ToArray());
    }

    /// <summary>Verifies stable branches preserve a representable negative subnormal derivative.</summary>
    [Fact]
    public void ShouldPreserveFiniteSubnormalDerivativeWhenGateIsLargeAndNegative()
    {
        // Given: Large finite gates on both stable sigmoid branches.
        TensorView gate = Binary32([-100F, 100F], 2);
        TensorView resultGradient = Binary32([1F, 1F], 2);

        // When: SiLU backward evaluates its sign-selected exponentials.
        TensorView inputGradient = SiluBackward.Execute(gate, resultGradient, Binary32Execution());

        // Then: The negative branch is a nonzero subnormal and the positive branch tends to one.
        float[] values = inputGradient.GetReadOnlyStorage<float>().ToArray();
        uint negativeBits = BitConverter.SingleToUInt32Bits(values[0]);
        Assert.Equal(0x8000_0000U, negativeBits & 0x8000_0000U);
        Assert.Equal(0U, negativeBits & 0x7F80_0000U);
        Assert.NotEqual(0U, negativeBits & 0x007F_FFFFU);
        Assert.Equal(1F, values[1]);
    }

    /// <summary>Verifies SiLU input gradients round to bf16 at the operator boundary.</summary>
    [Fact]
    public void ShouldRoundInputGradientToBFloat16WhenThatProfileIsResolved()
    {
        // Given: A zero bf16 gate and exactly representable result gradient three.
        TensorView gate = BFloat16Tensor([0F], 1);
        TensorView resultGradient = BFloat16Tensor([3F], 1);

        // When: SiLU backward executes under the bf16 profile.
        TensorView inputGradient = SiluBackward.Execute(gate, resultGradient, BFloat16Execution());

        // Then: The exact bf16 code for one and one half is retained.
        Assert.Equal(ElementDType.BFloat16, inputGradient.ElementDType);
        Assert.Equal(0x3FC0, BitConverter.BFloat16ToUInt16Bits(inputGradient.GetReadOnlyStorage<BFloat16>()[0]));
    }

    /// <summary>Verifies shape errors use the SiLU-specific stable identity.</summary>
    [Fact]
    public void ShouldRejectWhenSiluShapesDiffer()
    {
        // Given: A shape mismatch that also disagrees with the bf16 profile's storage.
        TensorView gate = Binary32([0F, 0F], 2);
        TensorView resultGradient = Binary32([1F, 1F], 1, 2);

        // When: SiLU backward validates the complete shape.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            SiluBackward.Execute(gate, resultGradient, BFloat16Execution())
        );

        // Then: The stable shape-mismatch identity is returned.
        Assert.Equal(OperatorException.ShapeMismatch, error.Code);
    }

    /// <summary>Verifies profile and storage dtype cannot silently diverge.</summary>
    [Fact]
    public void ShouldRejectWhenSiluStorageDiffersFromResolvedProfile()
    {
        // Given: Binary32 inputs paired with the bf16 execution profile.
        TensorView gate = Binary32([0F], 1);
        TensorView resultGradient = Binary32([1F], 1);

        // When: SiLU backward binds its monomorphic storage route.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            SiluBackward.Execute(gate, resultGradient, BFloat16Execution())
        );

        // Then: Silent dtype substitution is refused.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }
}
