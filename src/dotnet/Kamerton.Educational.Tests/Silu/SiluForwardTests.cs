using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Silu;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.Silu;

/// <summary>Verifies branch-stable GRAPH-001 SiLU evaluation.</summary>
public sealed class WhenSiluForwardExecutes
{
    /// <summary>Verifies both stable sigmoid branches avoid exponential overflow.</summary>
    [Fact]
    public void ShouldRemainFiniteWhenGateMagnitudesAreLarge()
    {
        // Given: Large finite gate values on both sides of zero.
        TensorView gate = Binary32([-100F, -0F, 0F, 100F], 2, 1, 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: SiLU evaluates through the sign-selected sigmoid branches.
        TensorView result = SiluForward.Execute(gate, execution);

        // Then: A rank-three shape is preserved, values are finite, and zero signs are retained.
        float[] values = result.GetReadOnlyStorage<float>().ToArray();
        Assert.Equal([2UL, 1UL, 2UL], result.Shape.Dimensions.ToArray());
        Assert.All(values, value => Assert.True(float.IsFinite(value)));
        Assert.Equal(0x8000_0000U, BitConverter.SingleToUInt32Bits(values[1]));
        Assert.Equal(0x0000_0000U, BitConverter.SingleToUInt32Bits(values[2]));
        Assert.Equal(100F, values[3]);
        uint negativeLargeBits = BitConverter.SingleToUInt32Bits(values[0]);
        Assert.Equal(0x8000_0000U, negativeLargeBits & 0x8000_0000U);
        Assert.Equal(0U, negativeLargeBits & 0x7F80_0000U);
        Assert.NotEqual(0U, negativeLargeBits & 0x007F_FFFFU);
    }

    /// <summary>Verifies bf16 stores occur after SiLU rather than before its product.</summary>
    [Fact]
    public void ShouldRoundSiluResultsToBFloat16WhenThatProfileIsResolved()
    {
        // Given: Exact bf16 gate inputs at minus one, zero, and plus one.
        TensorView gate = BFloat16Tensor([-1F, 0F, 1F], 1, 3);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: SiLU executes through the bf16 route.
        TensorView result = SiluForward.Execute(gate, execution);

        // Then: The expected rounded SiLU code points are retained.
        Assert.Equal(
            [0xBE8A, 0x0000, 0x3F3B],
            result
                .GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
    }

    /// <summary>Verifies iteration begins at the view's first logical storage address.</summary>
    [Fact]
    public void ShouldReadFirstLogicalElementWhenInputUsesOffsetStorage()
    {
        // Given: A poisoned prefix before logical negative and positive zero values.
        TensorView gate = TensorView.Admit(
            [100F, -0F, 0F],
            new TensorShape([2]),
            [1UL],
            1,
            3,
            [0],
            new NormalizedLayoutTransform([0], [1UL]),
            ElementDType.Binary32
        );
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: SiLU walks the offset view's logical index space.
        TensorView result = SiluForward.Execute(gate, execution);

        // Then: Iteration ignores the prefix and preserves both logical zero signs.
        float[] values = result.GetReadOnlyStorage<float>().ToArray();
        Assert.Equal(TensorViewClass.OffsetContiguous, gate.ViewClass);
        Assert.Equal(0x8000_0000U, BitConverter.SingleToUInt32Bits(values[0]));
        Assert.Equal(0x0000_0000U, BitConverter.SingleToUInt32Bits(values[1]));
    }

    /// <summary>Verifies profile and storage dtype cannot silently diverge.</summary>
    [Fact]
    public void ShouldRejectWhenStorageDoesNotMatchTheResolvedProfile()
    {
        // Given: A binary32 gate paired with the bf16 execution profile.
        TensorView gate = Binary32([1F], 1, 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: SiLU binds the execution storage route.
        OperatorException error = Assert.Throws<OperatorException>(() => SiluForward.Execute(gate, execution));

        // Then: Silent dtype substitution is rejected.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }
}
