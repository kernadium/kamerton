using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Engine.ScalarSemantics;

namespace Kamerton.Educational.Tests.ScalarSemantics;

/// <summary>Supplies operand-authenticating pass/fail witnesses for the strict-scalar battery.</summary>
internal sealed class StrictScalarSemanticsTestOperations : IStrictScalarWitnessOperations
{
    private static readonly ExpectedBinary32Call[] AddCalls =
    [
        new(StrictScalarWitnessId.RoundToNearestEvenLower, 0x3F80_0000U, 0x3380_0000U, 0x3F80_0000U),
        new(StrictScalarWitnessId.RoundToNearestEvenUpper, 0x3F80_0001U, 0x3380_0000U, 0x3F80_0002U),
    ];

    private static readonly ExpectedBinary32Call[] DivideCalls =
    [
        new(StrictScalarWitnessId.DivideOneThird, 0x3F80_0000U, 0x4040_0000U, 0x3EAA_AAABU),
        new(StrictScalarWitnessId.DivideMinimumSubnormalTieToZero, 0x0000_0001U, 0x4000_0000U, 0x0000_0000U),
        new(StrictScalarWitnessId.DivideMinimumSubnormalTieToEven, 0x0000_0003U, 0x4000_0000U, 0x0000_0002U),
    ];

    private static readonly ExpectedUnaryBinary32Call[] SquareRootCalls =
    [
        new(StrictScalarWitnessId.SquareRootMinimumSubnormal, 0x0000_0001U, 0x1A35_04F3U),
        new(StrictScalarWitnessId.SquareRootBelowOne, 0x3F7F_FFFFU, 0x3F7F_FFFFU),
    ];

    private readonly StrictScalarWitnessId? failedWitness;
    private int addCallIndex;
    private int divideCallIndex;
    private int logarithmCallIndex;
    private int squareRootCallIndex;

    internal StrictScalarSemanticsTestOperations(StrictScalarWitnessId? failedWitness = null)
    {
        this.failedWitness = failedWitness;
    }

    public double AddThenSubtract(double largeValue, double increment)
    {
        RequireBinary64(largeValue, 0x4340_0000_0000_0000UL, nameof(largeValue));
        RequireBinary64(increment, 0x3FF0_0000_0000_0000UL, nameof(increment));
        return Binary64(StrictScalarWitnessId.Binary64OperationStore, 0x0000_0000_0000_0000UL);
    }

    public float AddThenSubtract(float largeValue, float increment)
    {
        RequireBinary32(largeValue, 0x3F80_0000U, nameof(largeValue));
        RequireBinary32(increment, 0x3380_0000U, nameof(increment));
        return Binary32(StrictScalarWitnessId.Binary32OperationStore, 0x0000_0000U);
    }

    public double MultiplyThenAdd(double left, double right, double addend)
    {
        RequireBinary64(left, 0x3FF0_0000_0200_0000UL, nameof(left));
        RequireBinary64(right, 0x3FEF_FFFF_FC00_0000UL, nameof(right));
        RequireBinary64(addend, 0xBFF0_0000_0000_0000UL, nameof(addend));
        return Binary64(StrictScalarWitnessId.PlainMultiplyAddBinary64, 0x0000_0000_0000_0000UL);
    }

    public double FusedMultiplyAdd(double left, double right, double addend)
    {
        RequireBinary64(left, 0x3FF0_0000_0200_0000UL, nameof(left));
        RequireBinary64(right, 0x3FEF_FFFF_FC00_0000UL, nameof(right));
        RequireBinary64(addend, 0xBFF0_0000_0000_0000UL, nameof(addend));
        return Binary64(StrictScalarWitnessId.ExplicitFusedMultiplyAddBinary64, 0xBC90_0000_0000_0000UL);
    }

    public float SquareThenAdd(float first, float second)
    {
        RequireSquareOperands(first, second);
        return Binary32(StrictScalarWitnessId.PlainSquareSumBinary32, 0x3D68_3CEAU);
    }

    public float FusedSquareThenAdd(float first, float second)
    {
        RequireSquareOperands(first, second);
        return Binary32(StrictScalarWitnessId.ExplicitFusedSquareSumBinary32, 0x3D68_3CEBU);
    }

    public float Add(float left, float right)
    {
        ExpectedBinary32Call call = Next(AddCalls, ref addCallIndex, nameof(Add));
        RequireBinary32(left, call.FirstBits, nameof(left));
        RequireBinary32(right, call.SecondBits, nameof(right));
        return Binary32(call.WitnessId, call.OutputBits);
    }

    public float Divide(float numerator, float denominator)
    {
        ExpectedBinary32Call call = Next(DivideCalls, ref divideCallIndex, nameof(Divide));
        RequireBinary32(numerator, call.FirstBits, nameof(numerator));
        RequireBinary32(denominator, call.SecondBits, nameof(denominator));
        return Binary32(call.WitnessId, call.OutputBits);
    }

    public float SquareRoot(float value)
    {
        ExpectedUnaryBinary32Call call = Next(SquareRootCalls, ref squareRootCallIndex, nameof(SquareRoot));
        RequireBinary32(value, call.InputBits, nameof(value));
        return Binary32(call.WitnessId, call.OutputBits);
    }

    public float Log(float value)
    {
        ReadOnlySpan<StrictMathFiniteLogarithmKatRow> rows = StrictMathKatFixture.FiniteLogarithmRows;
        int rowIndex = logarithmCallIndex++;
        if ((uint)rowIndex >= (uint)rows.Length)
        {
            throw new InvalidOperationException($"Unexpected extra {nameof(Log)} witness call.");
        }

        StrictMathFiniteLogarithmKatRow row = rows[rowIndex];
        RequireBinary32(value, row.InputBits, nameof(value));
        return Binary32(StrictScalarSemantics.LogarithmWitnessId(rowIndex), row.ExpectedBits);
    }

    private static ExpectedBinary32Call Next(ExpectedBinary32Call[] calls, ref int index, string operation)
    {
        return (uint)index < (uint)calls.Length
            ? calls[index++]
            : throw new InvalidOperationException($"Unexpected extra {operation} witness call.");
    }

    private static ExpectedUnaryBinary32Call Next(ExpectedUnaryBinary32Call[] calls, ref int index, string operation)
    {
        return (uint)index < (uint)calls.Length
            ? calls[index++]
            : throw new InvalidOperationException($"Unexpected extra {operation} witness call.");
    }

    private static void RequireSquareOperands(float first, float second)
    {
        RequireBinary32(first, 0x3E72_7F24U, nameof(first));
        RequireBinary32(second, 0x3CCB_B16DU, nameof(second));
    }

    private static void RequireBinary32(float value, uint expectedBits, string parameterName)
    {
        if (BitConverter.SingleToUInt32Bits(value) != expectedBits)
        {
            throw new InvalidOperationException(
                $"Strict-scalar witness received an unexpected {parameterName} operand."
            );
        }
    }

    private static void RequireBinary64(double value, ulong expectedBits, string parameterName)
    {
        if (BitConverter.DoubleToUInt64Bits(value) != expectedBits)
        {
            throw new InvalidOperationException(
                $"Strict-scalar witness received an unexpected {parameterName} operand."
            );
        }
    }

    private float Binary32(StrictScalarWitnessId witnessId, uint expectedBits)
    {
        uint observedBits = expectedBits ^ Convert.ToUInt32(witnessId == failedWitness);
        return BitConverter.UInt32BitsToSingle(observedBits);
    }

    private double Binary64(StrictScalarWitnessId witnessId, ulong expectedBits)
    {
        ulong observedBits = expectedBits ^ Convert.ToUInt64(witnessId == failedWitness);
        return BitConverter.UInt64BitsToDouble(observedBits);
    }

    private readonly record struct ExpectedBinary32Call(
        StrictScalarWitnessId WitnessId,
        uint FirstBits,
        uint SecondBits,
        uint OutputBits
    );

    private readonly record struct ExpectedUnaryBinary32Call(
        StrictScalarWitnessId WitnessId,
        uint InputBits,
        uint OutputBits
    );
}
