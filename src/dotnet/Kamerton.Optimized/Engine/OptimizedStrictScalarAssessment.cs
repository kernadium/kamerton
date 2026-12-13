using System;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Configuration;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Optimized.Engine;

/// <summary>
/// dotnet_optimized executes and classifies its own initialization scalar witnesses, never dotnet_educational's
/// predicate.
/// </summary>
internal sealed class OptimizedStrictScalarAssessment
{
    internal const string BatteryRevision = "strict_scalar_semantics_battery_v1";
    internal const int WitnessCount = 25;

    private readonly ulong[] observedBits;

    // Contract: first thirteen witnesses are the frozen store/FMA/rounding/division/sqrt battery;
    // the remaining twelve expected log results come from the authenticated canonical fixture.
    private static ReadOnlySpan<ulong> ArithmeticExpectedBits =>
        [
            0,
            0,
            0,
            0xBC90_0000_0000_0000UL,
            0x3D68_3CEA,
            0x3D68_3CEB,
            0x3F80_0000,
            0x3F80_0002,
            0x3EAA_AAAB,
            0,
            2,
            0x1A35_04F3,
            0x3F7F_FFFF,
        ];

    internal OptimizedStrictScalarAssessment(ReadOnlySpan<ulong> observedBits, string runtimeIdentity)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(runtimeIdentity);
        if (
            observedBits.Length != WitnessCount
            || StrictMathKatFixture.FiniteLogarithmRows.Length != WitnessCount - ArithmeticExpectedBits.Length
        )
        {
            throw new ArgumentException(
                "Strict scalar observation requires the complete ordered battery.",
                nameof(observedBits)
            );
        }

        this.observedBits = observedBits.ToArray();
        RuntimeIdentity = runtimeIdentity;
        IsSupported = AllPassed();
    }

    internal string RuntimeIdentity { get; }
    internal bool IsSupported { get; }
    internal ReadOnlySpan<ulong> ObservedBits => observedBits;

    internal static OptimizedStrictScalarAssessment Evaluate()
    {
        ulong[] results = new ulong[WitnessCount];
        ObserveEnvironment(
            results,
            BitConverter.UInt64BitsToDouble(0x4340_0000_0000_0000),
            BitConverter.UInt64BitsToDouble(0x3FF0_0000_0200_0000),
            BitConverter.UInt64BitsToDouble(0x3FEF_FFFF_FC00_0000),
            Float(0x3380_0000),
            Float(0x3E72_7F24),
            Float(0x3CCB_B16D),
            Float(0x3F80_0001)
        );
        CorrectlyRoundedBinary32NormalMath provider = CorrectlyRoundedBinary32NormalMath.Create(BatteryRevision);
        results[8] = Bits(provider.Divide32(1.0F, 3.0F));
        results[9] = Bits(provider.Divide32(Float(1), 2.0F));
        results[10] = Bits(provider.Divide32(Float(3), 2.0F));
        results[11] = Bits(provider.SquareRoot32(Float(1)));
        results[12] = Bits(provider.SquareRoot32(Float(0x3F7F_FFFF)));
        ReadOnlySpan<StrictMathFiniteLogarithmKatRow> rows = StrictMathKatFixture.FiniteLogarithmRows;
        for (int index = 0; index < rows.Length; index++)
        {
            results[ArithmeticExpectedBits.Length + index] = Bits(provider.Log32(Float(rows[index].InputBits)));
        }

        string runtime = string.Join(
            '|',
            RuntimeInformation.FrameworkDescription,
            RuntimeInformation.RuntimeIdentifier,
            RuntimeInformation.ProcessArchitecture.ToString(),
            "workers=" + ProcessorTopology.DefaultWorkerCount.ToString(CultureInfo.InvariantCulture)
        );
        return new OptimizedStrictScalarAssessment(results, runtime);
    }

    internal static ulong ExpectedBitsAt(int index)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, WitnessCount);
        return index < ArithmeticExpectedBits.Length
            ? ArithmeticExpectedBits[index]
            : StrictMathKatFixture.FiniteLogarithmRows[index - ArithmeticExpectedBits.Length].ExpectedBits;
    }

    private bool AllPassed()
    {
        for (int index = 0; index < observedBits.Length; index++)
        {
            if (observedBits[index] != ExpectedBitsAt(index))
            {
                return false;
            }
        }

        return true;
    }

    // No inlining: these actual runtime operands must not become compile-time folded witnesses.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ObserveEnvironment(
        Span<ulong> results,
        double large,
        double left,
        double right,
        float halfUlp,
        float first,
        float second,
        float nextOne
    )
    {
        double rounded64 = large + 1.0;
        float rounded32 = 1.0F + halfUlp;
        double product = left * right;
        float firstSquared = first * first;
        float secondSquared = second * second;
        results[0] = BitConverter.DoubleToUInt64Bits(rounded64 - large);
        results[1] = Bits(rounded32 - 1.0F);
        results[2] = BitConverter.DoubleToUInt64Bits(product - 1.0);
        results[3] = BitConverter.DoubleToUInt64Bits(Math.FusedMultiplyAdd(left, right, -1.0));
        results[4] = Bits(firstSquared + secondSquared);
        results[5] = Bits(MathF.FusedMultiplyAdd(first, first, secondSquared));
        results[6] = Bits(1.0F + halfUlp);
        results[7] = Bits(nextOne + halfUlp);
    }

    private static float Float(uint bits)
    {
        return BitConverter.UInt32BitsToSingle(bits);
    }

    private static ulong Bits(float value)
    {
        return BitConverter.SingleToUInt32Bits(value);
    }
}
