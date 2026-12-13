using System;
using System.Reflection;
using Xunit;
using Xunit.v3;

[assembly: Parallelization(MaxThreads = 8)]

namespace Kamerton.DataTypes.Tests;

/// <summary>Pins the shared finite primitives without deriving expected bits from their implementation.</summary>
public sealed class Binary32ArithmeticTests
{
    /// <summary>Checks IEEE midpoint parity, signed zero and independently specified result bits.</summary>
    /// <param name="operation">The selected primitive.</param>
    /// <param name="leftBits">The exact first operand.</param>
    /// <param name="rightBits">The exact second operand, unused by square root.</param>
    /// <param name="expectedBits">The independently specified rounded result.</param>
    [Theory]
    [InlineData("add", 0x3F80_0000U, 0x3380_0000U, 0x3F80_0000U, Label = "add-halfway-even")]
    [InlineData("subtract", 0x3F80_0000U, 0x3300_0000U, 0x3F80_0000U, Label = "subtract-halfway-even")]
    [InlineData("multiply", 0x3F80_0001U, 0x3F80_0001U, 0x3F80_0002U, Label = "multiply-rounded-product")]
    [InlineData("divide", 0x3F80_0000U, 0x4040_0000U, 0x3EAA_AAABU, Label = "divide-one-third")]
    [InlineData("sqrt", 0x4000_0000U, 0U, 0x3FB5_04F3U, Label = "sqrt-two")]
    [InlineData("add", 0x8000_0000U, 0x8000_0000U, 0x8000_0000U, Label = "add-negative-zero")]
    [InlineData("sqrt", 0x8000_0000U, 0U, 0x8000_0000U, Label = "sqrt-negative-zero")]
    public void ShouldReturnExactBitsWhenFinitePrimitiveExecutes(
        string operation,
        uint leftBits,
        uint rightBits,
        uint expectedBits
    )
    {
        // Given: Exact binary32 operands and an independent expected bit pattern.
        float left = BitConverter.UInt32BitsToSingle(leftBits);
        float right = BitConverter.UInt32BitsToSingle(rightBits);

        // When: The selected shared primitive executes one rounded operation.
        float result = Execute(operation, left, right);

        // Then: The result includes the exact prescribed tie and signed-zero behavior.
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(result));
    }

    /// <summary>Checks every primitive keeps the existing nonfinite failure and role text.</summary>
    /// <param name="operation">The selected primitive.</param>
    /// <param name="leftBits">The exact first operand.</param>
    /// <param name="rightBits">The exact second operand.</param>
    [Theory]
    [InlineData("add", 0x7F7F_FFFFU, 0x7F7F_FFFFU, Label = "add-overflow")]
    [InlineData("subtract", 0x7F7F_FFFFU, 0xFF7F_FFFFU, Label = "subtract-overflow")]
    [InlineData("multiply", 0x7F7F_FFFFU, 0x4000_0000U, Label = "multiply-overflow")]
    [InlineData("divide", 0x3F80_0000U, 0U, Label = "divide-zero")]
    [InlineData("sqrt", 0xBF80_0000U, 0U, Label = "sqrt-negative")]
    public void ShouldRefuseWhenPrimitiveResultIsNonFinite(string operation, uint leftBits, uint rightBits)
    {
        // Given: Finite operands whose selected operation produces infinity or NaN.
        float left = BitConverter.UInt32BitsToSingle(leftBits);
        float right = BitConverter.UInt32BitsToSingle(rightBits);

        // When: The shared primitive validates its rounded result.
        NonFiniteException error = Assert.Throws<NonFiniteException>(() => Execute(operation, left, right));

        // Then: The failure retains the original role-bearing finite-check contract.
        Assert.Equal("primitive KAT must be finite.", error.Message);
    }

    /// <summary>Checks a multiply/subtract witness cannot contract into one FMA.</summary>
    [Fact]
    public void ShouldKeepSeparateRoundingsWhenAnFmaWouldRetainALowProductBit()
    {
        // Given: (1+2^-23)*(1-2^-23) = 1-2^-46 before the binary32 product store.
        float left = BitConverter.UInt32BitsToSingle(0x3F80_0001U);
        float right = BitConverter.UInt32BitsToSingle(0x3F7F_FFFEU);

        // When: Multiplication rounds before the following subtraction.
        float product = Binary32Arithmetic.Multiply(left, right, "product");
        float difference = Binary32Arithmetic.Subtract(product, 1.0F, "difference");

        // Then: The product is one and the difference is positive zero, not the fused -2^-46.
        Assert.Equal(0x3F80_0000U, BitConverter.SingleToUInt32Bits(product));
        Assert.Equal(0U, BitConverter.SingleToUInt32Bits(difference));
    }

    /// <summary>Checks the no-contraction method boundary is pinned on all five primitives.</summary>
    [Fact]
    public void ShouldKeepNoInliningWhenEachSharedPrimitiveIsReflected()
    {
        // Given: The complete approved five-primitive inventory.
        string[] names =
        [
            nameof(Binary32Arithmetic.Add),
            nameof(Binary32Arithmetic.Subtract),
            nameof(Binary32Arithmetic.Multiply),
            nameof(Binary32Arithmetic.Divide),
            nameof(Binary32Arithmetic.SquareRoot),
        ];

        // When: Each actual method's implementation flags are read.
        foreach (string name in names)
        {
            MethodInfo? method = typeof(Binary32Arithmetic).GetMethod(
                name,
                BindingFlags.NonPublic | BindingFlags.Static
            );

            // Then: Every named method exists and forbids inlining across its rounding boundary.
            Assert.NotNull(method);
            Assert.True((method.GetMethodImplementationFlags() & MethodImplAttributes.NoInlining) != 0);
        }
    }

    private static float Execute(string operation, float left, float right)
    {
        return operation switch
        {
            "add" => Binary32Arithmetic.Add(left, right, "primitive KAT"),
            "subtract" => Binary32Arithmetic.Subtract(left, right, "primitive KAT"),
            "multiply" => Binary32Arithmetic.Multiply(left, right, "primitive KAT"),
            "divide" => Binary32Arithmetic.Divide(left, right, "primitive KAT"),
            "sqrt" => Binary32Arithmetic.SquareRoot(left, "primitive KAT"),
            _ => throw new InvalidOperationException("Unknown primitive test operation."),
        };
    }
}
