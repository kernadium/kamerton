using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Educational.Engine.ScalarSemantics;

internal interface IStrictScalarWitnessOperations
{
    double AddThenSubtract(double largeValue, double increment);

    float AddThenSubtract(float largeValue, float increment);

    double MultiplyThenAdd(double left, double right, double addend);

    double FusedMultiplyAdd(double left, double right, double addend);

    float SquareThenAdd(float first, float second);

    float FusedSquareThenAdd(float first, float second);

    float Add(float left, float right);

    float Divide(float numerator, float denominator);

    float SquareRoot(float value);

    float Log(float value);
}

internal static class StrictScalarSemantics
{
    internal const string BatteryRevision = "strict_scalar_semantics_battery_v1";
    internal const int WitnessCount = 25;

    private const ulong PositiveZeroBinary64Bits = 0x0000_0000_0000_0000UL;
    private const ulong NegativeTwoToFiftyFourBinary64Bits = 0xBC90_0000_0000_0000UL;

    internal static StrictScalarSemanticsAssessment EvaluateProduction()
    {
        return Evaluate(new RuntimeStrictScalarWitnessOperations());
    }

    internal static StrictScalarSemanticsAssessment Evaluate(IStrictScalarWitnessOperations operations)
    {
        ArgumentNullException.ThrowIfNull(operations);
        StrictScalarWitnessResult[] results =
        [
            .. EnvironmentWitnesses(operations),
            .. DivisionAndSquareRootWitnesses(operations),
            .. LogarithmWitnesses(operations),
        ];
        return new StrictScalarSemanticsAssessment(
            results,
            BatteryRevision,
            RuntimeIdentity(),
            StrictMathKatFixture.Identity
        );
    }

    private static StrictScalarWitnessResult[] EnvironmentWitnesses(IStrictScalarWitnessOperations operations)
    {
        double largeBinary64 = BitConverter.UInt64BitsToDouble(0x4340_0000_0000_0000UL);
        double multiplyLeft = BitConverter.UInt64BitsToDouble(0x3FF0_0000_0200_0000UL);
        double multiplyRight = BitConverter.UInt64BitsToDouble(0x3FEF_FFFF_FC00_0000UL);
        double negativeOne = -1.0;
        float halfBinary32Ulp = BitConverter.UInt32BitsToSingle(0x3380_0000U);
        float squareFirst = BitConverter.UInt32BitsToSingle(0x3E72_7F24U);
        float squareSecond = BitConverter.UInt32BitsToSingle(0x3CCB_B16DU);

        return
        [
            Binary64Result(
                StrictScalarWitnessId.Binary64OperationStore,
                PositiveZeroBinary64Bits,
                operations.AddThenSubtract(largeBinary64, 1.0)
            ),
            Binary32Result(
                StrictScalarWitnessId.Binary32OperationStore,
                0x0000_0000U,
                operations.AddThenSubtract(1.0F, halfBinary32Ulp)
            ),
            Binary64Result(
                StrictScalarWitnessId.PlainMultiplyAddBinary64,
                PositiveZeroBinary64Bits,
                operations.MultiplyThenAdd(multiplyLeft, multiplyRight, negativeOne)
            ),
            Binary64Result(
                StrictScalarWitnessId.ExplicitFusedMultiplyAddBinary64,
                NegativeTwoToFiftyFourBinary64Bits,
                operations.FusedMultiplyAdd(multiplyLeft, multiplyRight, negativeOne)
            ),
            Binary32Result(
                StrictScalarWitnessId.PlainSquareSumBinary32,
                0x3D68_3CEAU,
                operations.SquareThenAdd(squareFirst, squareSecond)
            ),
            Binary32Result(
                StrictScalarWitnessId.ExplicitFusedSquareSumBinary32,
                0x3D68_3CEBU,
                operations.FusedSquareThenAdd(squareFirst, squareSecond)
            ),
            Binary32Result(
                StrictScalarWitnessId.RoundToNearestEvenLower,
                0x3F80_0000U,
                operations.Add(1.0F, halfBinary32Ulp)
            ),
            Binary32Result(
                StrictScalarWitnessId.RoundToNearestEvenUpper,
                0x3F80_0002U,
                operations.Add(BitConverter.UInt32BitsToSingle(0x3F80_0001U), halfBinary32Ulp)
            ),
        ];
    }

    private static StrictScalarWitnessResult[] DivisionAndSquareRootWitnesses(IStrictScalarWitnessOperations operations)
    {
        return
        [
            Binary32Result(StrictScalarWitnessId.DivideOneThird, 0x3EAA_AAABU, operations.Divide(1.0F, 3.0F)),
            Binary32Result(
                StrictScalarWitnessId.DivideMinimumSubnormalTieToZero,
                0x0000_0000U,
                operations.Divide(BitConverter.UInt32BitsToSingle(0x0000_0001U), 2.0F)
            ),
            Binary32Result(
                StrictScalarWitnessId.DivideMinimumSubnormalTieToEven,
                0x0000_0002U,
                operations.Divide(BitConverter.UInt32BitsToSingle(0x0000_0003U), 2.0F)
            ),
            Binary32Result(
                StrictScalarWitnessId.SquareRootMinimumSubnormal,
                0x1A35_04F3U,
                operations.SquareRoot(BitConverter.UInt32BitsToSingle(0x0000_0001U))
            ),
            Binary32Result(
                StrictScalarWitnessId.SquareRootBelowOne,
                0x3F7F_FFFFU,
                operations.SquareRoot(BitConverter.UInt32BitsToSingle(0x3F7F_FFFFU))
            ),
        ];
    }

    private static StrictScalarWitnessResult[] LogarithmWitnesses(IStrictScalarWitnessOperations operations)
    {
        ReadOnlySpan<StrictMathFiniteLogarithmKatRow> rows = StrictMathKatFixture.FiniteLogarithmRows;
        StrictScalarWitnessResult[] results = new StrictScalarWitnessResult[rows.Length];
        for (int rowIndex = 0; rowIndex < rows.Length; rowIndex++)
        {
            StrictMathFiniteLogarithmKatRow row = rows[rowIndex];
            results[rowIndex] = Binary32Result(
                LogarithmWitnessId(rowIndex),
                row.ExpectedBits,
                operations.Log(BitConverter.UInt32BitsToSingle(row.InputBits))
            );
        }

        return results;
    }

    internal static StrictScalarWitnessId LogarithmWitnessId(int finiteRowIndex)
    {
        int witnessValue = checked((int)StrictScalarWitnessId.LogMinimumSubnormal + finiteRowIndex);
        if (
            !(
                (uint)finiteRowIndex < (uint)StrictMathKatFixture.FiniteLogarithmRows.Length
                && witnessValue <= (int)StrictScalarWitnessId.LogMaximumFinite
            )
        )
        {
            throw new ArgumentOutOfRangeException(nameof(finiteRowIndex));
        }

        return (StrictScalarWitnessId)witnessValue;
    }

    private static StrictScalarWitnessResult Binary32Result(
        StrictScalarWitnessId witnessId,
        uint expectedBits,
        float observed
    )
    {
        return new StrictScalarWitnessResult(witnessId, expectedBits, BitConverter.SingleToUInt32Bits(observed));
    }

    private static StrictScalarWitnessResult Binary64Result(
        StrictScalarWitnessId witnessId,
        ulong expectedBits,
        double observed
    )
    {
        return new StrictScalarWitnessResult(witnessId, expectedBits, BitConverter.DoubleToUInt64Bits(observed));
    }

    private static string RuntimeIdentity()
    {
        return string.Join(
            '|',
            RuntimeInformation.FrameworkDescription,
            RuntimeInformation.RuntimeIdentifier,
            RuntimeInformation.ProcessArchitecture.ToString()
        );
    }

    private sealed class RuntimeStrictScalarWitnessOperations : IStrictScalarWitnessOperations
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        public double AddThenSubtract(double largeValue, double increment)
        {
            double rounded = largeValue + increment;
            return rounded - largeValue;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public float AddThenSubtract(float largeValue, float increment)
        {
            float rounded = largeValue + increment;
            return rounded - largeValue;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public double MultiplyThenAdd(double left, double right, double addend)
        {
            double roundedProduct = left * right;
            return roundedProduct + addend;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public double FusedMultiplyAdd(double left, double right, double addend)
        {
            return Math.FusedMultiplyAdd(left, right, addend);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public float SquareThenAdd(float first, float second)
        {
            float firstSquared = first * first;
            float secondSquared = second * second;
            return firstSquared + secondSquared;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public float FusedSquareThenAdd(float first, float second)
        {
            float secondSquared = second * second;
            return MathF.FusedMultiplyAdd(first, first, secondSquared);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public float Add(float left, float right)
        {
            return left + right;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public float Divide(float numerator, float denominator)
        {
            return numerator / denominator;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public float SquareRoot(float value)
        {
            return MathF.Sqrt(value);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public float Log(float value)
        {
            return CoreMathBinary32Logarithm.Log(value);
        }
    }
}
