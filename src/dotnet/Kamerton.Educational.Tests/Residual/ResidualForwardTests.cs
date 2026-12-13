using System;
using System.Linq;
using System.Numerics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Residual;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.Residual;

/// <summary>Verifies GRAPH-001 residual addition and compute-mode stores.</summary>
public sealed class WhenResidualForwardExecutes
{
    /// <summary>Verifies elementwise residual addition in logical view order.</summary>
    [Fact]
    public void ShouldAddEveryLogicalElementWhenBinary32ShapesMatch()
    {
        // Given: Two equal-shaped residual tensors.
        TensorView residual = Binary32([1F, -2F, 3F, 4F], 2, 2);
        TensorView delta = Binary32([3F, 2F, -1F, 0.5F], 2, 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The block delta is added to the residual stream.
        TensorView result = ResidualForward.Execute(residual, delta, execution);

        // Then: The exact row-major logical sum is stored.
        Assert.Equal([4F, 0F, 2F, 4.5F], result.GetReadOnlyStorage<float>().ToArray());
    }

    /// <summary>Verifies residual results round to bf16 at the declared store.</summary>
    [Fact]
    public void ShouldStoreBFloat16ResultsWhenThatProfileIsResolved()
    {
        // Given: Exactly representable bf16 operands.
        TensorView residual = BFloat16Tensor([1.5F, -1F], 1, 2);
        TensorView delta = BFloat16Tensor([0.5F, 0.25F], 1, 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: Residual addition executes through the bf16 route.
        TensorView result = ResidualForward.Execute(residual, delta, execution);

        // Then: Exact bf16 codes represent two and minus three quarters.
        Assert.Equal(
            [0x4000, 0xBF40],
            result
                .GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
    }

    /// <summary>Verifies the full residual shape must match before addition.</summary>
    [Fact]
    public void ShouldRejectWhenResidualShapesDiffer()
    {
        // Given: Equal element counts arranged as different logical shapes.
        TensorView residual = Binary32([1F, 2F], 1, 2);
        TensorView delta = Binary32([1F, 2F], 2, 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: Residual addition validates both logical shapes.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            ResidualForward.Execute(residual, delta, execution)
        );

        // Then: Equal storage length cannot substitute for equal shape.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
    }
}
