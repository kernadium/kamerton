using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;
using ResidualBackwardResult = Kamerton.Optimized.Kernels.ResidualBackwardResult<float>;
using SwiGluBackwardResult = Kamerton.Optimized.Kernels.SwiGluBackwardResult<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies dotnet_optimized's optimized conversion, activation, gate, and residual operations.</summary>
public sealed class ElementwiseKernelTests
{
    /// <summary>Verifies the registered route executes more than one fp32 lane at a time.</summary>
    [Fact]
    public void ShouldExposeHardwareVectorWidthWhenOptimizedRouteRuns()
    {
        // Given: The dotnet_optimized route is registered specifically as cpu_simd.

        // When: Its project-owned SIMD primitive resolves the host vector width.
        SimdExecution.RequireAvailable();

        // Then: Hardware acceleration supplies a genuine multi-lane vector.
        Assert.True(SimdExecution.LaneCount > 1);
    }

    /// <summary>Verifies equal-dtype conversion is explicit, exact, and nonaliasing.</summary>
    [Fact]
    public void ShouldReturnFreshExactStorageWhenFp32DTypeConversionRuns()
    {
        // Given: A finite fp32 tensor on the only dotnet_optimized dtype route.
        FloatTensor source = VectorTensor([1.0F, -0.0F, float.Epsilon]);

        // When: The explicit dtype-conversion operation executes.
        FloatTensor converted = DTypeKernel.Convert(source, ElementDType.Binary32, ElementDType.Binary32);

        // Then: Bits and shape are preserved in fresh storage.
        Assert.Equal(source.Shape, converted.Shape);
        Assert.Equal(source.Values.ToArray(), converted.Values.ToArray());
        Assert.NotSame(source.StorageIdentity, converted.StorageIdentity);
    }

    /// <summary>Verifies conversion rejects non-finite input before publishing fresh storage.</summary>
    [Fact]
    public void ShouldRefuseWhenDTypeConversionInputIsNonFinite()
    {
        // Given: An admitted tensor carrying a non-finite payload.
        FloatTensor source = VectorTensor([float.NaN]);

        // When: Conversion binds the fp32 route.
        KernelException error = Assert.Throws<KernelException>(() =>
            DTypeKernel.Convert(source, ElementDType.Binary32, ElementDType.Binary32)
        );

        // Then: The stable non-finite refusal is returned.
        Assert.Equal(KernelException.NonFinite, error.Code);
    }

    /// <summary>Verifies stable SiLU branches and signed-zero behavior across SIMD and tail lanes.</summary>
    [Fact]
    public void ShouldRemainFiniteWhenSiluForwardUsesBothStableBranches()
    {
        // Given: A vector-plus-tail input containing extreme values and both signed zeros.
        float[] values = RepeatingValues(-100.0F, 100.0F);
        values[^3] = -0.0F;
        values[^2] = 0.0F;
        values[^1] = 1.0F;
        FloatTensor gate = VectorTensor(values);

        // When: The hybrid SIMD/scalar-transcendental SiLU operation executes.
        FloatTensor result = SiluKernel.Forward(gate);

        // Then: Every result is finite and declared signed-zero behavior is retained.
        Assert.All(result.Values.ToArray(), value => Assert.True(float.IsFinite(value)));
        Assert.Equal(0x8000_0000U, BitConverter.SingleToUInt32Bits(result.Values[^3]));
        Assert.Equal(0x0000_0000U, BitConverter.SingleToUInt32Bits(result.Values[^2]));
        Assert.Equal(100.0F, result.Values[1]);
    }

    /// <summary>Verifies the SiLU derivative multiplies the complete upstream gradient.</summary>
    [Fact]
    public void ShouldApplyHalfGradientWhenSiluBackwardReceivesZeroGate()
    {
        // Given: Vector-plus-tail zero gates and upstream gradient two.
        float[] zero = new float[SimdExecution.LaneCount + 3];
        float[] upstream = RepeatingValues(2.0F, 2.0F);

        // When: SiLU backward evaluates every lane.
        FloatTensor result = SiluKernel.Backward(VectorTensor(zero), VectorTensor(upstream));

        // Then: SiLU'(0)=1/2 makes every returned gradient exactly one.
        Assert.All(result.Values.ToArray(), value => Assert.Equal(1.0F, value));
    }

    /// <summary>Verifies SwiGLU evaluates raw gates in vector bodies and the scalar tail.</summary>
    [Fact]
    public void ShouldMultiplyEveryLaneWhenSwiGluForwardRuns()
    {
        // Given: Rank-two operands whose width crosses the SIMD tail boundary.
        float[] up = RepeatingValues(2.0F, -3.0F);
        float[] gate = RepeatingValues(0.0F, 1000.0F);

        // When: SwiGLU evaluates SiLU internally before its declared output store.
        FloatTensor result = SwiGluKernel.Forward(MatrixTensor(up), MatrixTensor(gate));

        // Then: Both vector lanes and the scalar tail contain exact products.
        for (int index = 0; index < up.Length; index++)
        {
            Assert.Equal(up[index] * gate[index], result.Values[index]);
        }
    }

    /// <summary>Verifies SwiGLU backward returns fresh gradients for both operands.</summary>
    [Fact]
    public void ShouldReturnBothFreshProductsWhenSwiGluBackwardRuns()
    {
        // Given: Exact rank-two operands and a nonunit result gradient.
        float[] up = RepeatingValues(2.0F, 3.0F);
        float[] gate = RepeatingValues(0.0F, 1000.0F);
        float[] upstream = RepeatingValues(6.0F, 7.0F);

        // When: SwiGLU backward applies the product rule at its stored boundary.
        SwiGluBackwardResult result = SwiGluKernel.Backward(
            MatrixTensor(up),
            MatrixTensor(gate),
            MatrixTensor(upstream)
        );

        // Then: Each returned operand gradient has the expected independent product.
        for (int index = 0; index < up.Length; index++)
        {
            Assert.Equal(upstream[index] * gate[index], result.UpProjectionGradient.Values[index]);
            float derivative = gate[index] == 0.0F ? 0.5F : 1.0F;
            Assert.Equal(upstream[index] * up[index] * derivative, result.GateGradient.Values[index]);
        }

        Assert.NotSame(result.UpProjectionGradient.StorageIdentity, result.GateGradient.StorageIdentity);
    }

    /// <summary>Verifies residual forward adds both vector and tail elements.</summary>
    [Fact]
    public void ShouldAddEveryLaneWhenResidualForwardRuns()
    {
        // Given: Rank-two residual and block-delta operands.
        float[] residual = RepeatingValues(1.0F, -2.0F);
        float[] delta = RepeatingValues(3.0F, 4.0F);

        // When: The SIMD residual operation executes.
        FloatTensor result = ResidualKernel.Forward(MatrixTensor(residual), MatrixTensor(delta));

        // Then: Every logical element equals the exact residual sum.
        for (int index = 0; index < residual.Length; index++)
        {
            Assert.Equal(residual[index] + delta[index], result.Values[index]);
        }
    }

    /// <summary>Verifies residual backward returns two independent identity-edge gradients.</summary>
    [Fact]
    public void ShouldReturnTwoFreshCopiesWhenResidualBackwardRuns()
    {
        // Given: A rank-two next-stream gradient.
        FloatTensor upstream = MatrixTensor(RepeatingValues(1.0F, -2.0F));

        // When: The residual backward operation executes.
        ResidualBackwardResult result = ResidualKernel.Backward(upstream);

        // Then: Both outputs equal the source but share no writable storage.
        Assert.Equal(upstream.Values.ToArray(), result.ResidualStreamGradient.Values.ToArray());
        Assert.Equal(upstream.Values.ToArray(), result.DownProjectionGradient.Values.ToArray());
        Assert.NotSame(upstream.StorageIdentity, result.ResidualStreamGradient.StorageIdentity);
        Assert.NotSame(upstream.StorageIdentity, result.DownProjectionGradient.StorageIdentity);
        Assert.NotSame(result.ResidualStreamGradient.StorageIdentity, result.DownProjectionGradient.StorageIdentity);
    }

    /// <summary>Verifies rank validation precedes arithmetic for graph-specific operations.</summary>
    [Fact]
    public void ShouldRejectWhenResidualOperandsAreNotRankTwo()
    {
        // Given: Equal rank-one operands that are not residual-stream matrices.
        FloatTensor left = VectorTensor([1.0F]);
        FloatTensor right = VectorTensor([2.0F]);

        // When: Residual forward validates its graph shape.
        KernelException error = Assert.Throws<KernelException>(() => ResidualKernel.Forward(left, right));

        // Then: The stable rank refusal is returned before numerical work.
        Assert.Equal(KernelException.RankMismatch, error.Code);
    }

    private static float[] RepeatingValues(float evenValue, float oddValue)
    {
        float[] values = new float[SimdExecution.LaneCount + 3];
        for (int index = 0; index < values.Length; index++)
        {
            values[index] = (index & 1) == 0 ? evenValue : oddValue;
        }

        return values;
    }

    private static FloatTensor MatrixTensor(float[] values)
    {
        return FloatTensor.Create(values, new TensorShape([1, checked((ulong)values.Length)]));
    }

    private static FloatTensor VectorTensor(float[] values)
    {
        return FloatTensor.Create(values, new TensorShape([checked((ulong)values.Length)]));
    }
}
