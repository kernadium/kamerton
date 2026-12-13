using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.Engine.ScalarSemantics;

internal enum StrictScalarWitnessId
{
    Binary64OperationStore,
    Binary32OperationStore,
    PlainMultiplyAddBinary64,
    ExplicitFusedMultiplyAddBinary64,
    PlainSquareSumBinary32,
    ExplicitFusedSquareSumBinary32,
    RoundToNearestEvenLower,
    RoundToNearestEvenUpper,
    DivideOneThird,
    DivideMinimumSubnormalTieToZero,
    DivideMinimumSubnormalTieToEven,
    SquareRootMinimumSubnormal,
    SquareRootBelowOne,
    LogMinimumSubnormal,
    LogMaximumSubnormal,
    LogMinimumNormal,
    LogMinimumNormalSuccessor,
    LogOneHalf,
    LogInverseSquareRootTwo,
    LogOnePredecessor,
    LogOne,
    LogOneSuccessor,
    LogTwo,
    LogTenSuccessor,
    LogMaximumFinite,
}

internal readonly record struct StrictScalarWitnessResult(
    StrictScalarWitnessId WitnessId,
    ulong ExpectedBits,
    ulong ObservedBits
)
{
    internal bool Passed => ExpectedBits == ObservedBits;
}

internal sealed class StrictScalarSemanticsAssessment
{
    private readonly StrictScalarWitnessResult[] witnessResults;

    internal StrictScalarSemanticsAssessment(
        StrictScalarWitnessResult[] witnessResults,
        string batteryRevision,
        string executedRuntimeIdentity,
        StrictMathFixtureIdentity fixtureIdentity
    )
    {
        ArgumentNullException.ThrowIfNull(witnessResults);
        RequireBatteryRevision(batteryRevision);
        ArgumentException.ThrowIfNullOrWhiteSpace(executedRuntimeIdentity);
        RequireFixtureIdentity(fixtureIdentity);
        RequireCompleteCanonicalWitnessSet(witnessResults);

        this.witnessResults = (StrictScalarWitnessResult[])witnessResults.Clone();
        BatteryRevision = batteryRevision;
        ExecutedRuntimeIdentity = executedRuntimeIdentity;
        FixtureIdentity = fixtureIdentity;
        IsSupported = AllPassed(this.witnessResults);
    }

    internal string BatteryRevision { get; }

    internal string ExecutedRuntimeIdentity { get; }

    internal StrictMathFixtureIdentity FixtureIdentity { get; }

    internal bool IsSupported { get; }

    internal ReadOnlySpan<StrictScalarWitnessResult> WitnessResults => witnessResults;

    private static bool AllPassed(ReadOnlySpan<StrictScalarWitnessResult> results)
    {
        foreach (StrictScalarWitnessResult result in results)
        {
            if (!result.Passed)
            {
                return false;
            }
        }

        return true;
    }

    private static void RequireBatteryRevision(string batteryRevision)
    {
        if (!string.Equals(batteryRevision, StrictScalarSemantics.BatteryRevision, StringComparison.Ordinal))
        {
            throw new ArgumentException(
                "Strict scalar-semantics assessment has an unknown battery revision.",
                nameof(batteryRevision)
            );
        }
    }

    private static void RequireCompleteCanonicalWitnessSet(ReadOnlySpan<StrictScalarWitnessResult> results)
    {
        if (results.Length != StrictScalarSemantics.WitnessCount)
        {
            throw new ArgumentException(
                "Strict scalar-semantics assessment must contain the complete witness set.",
                nameof(results)
            );
        }

        for (int index = 0; index < results.Length; index++)
        {
            if (results[index].WitnessId != (StrictScalarWitnessId)index)
            {
                throw new ArgumentException(
                    "Strict scalar-semantics witnesses must use the closed canonical order.",
                    nameof(results)
                );
            }
        }
    }

    private static void RequireFixtureIdentity(StrictMathFixtureIdentity fixtureIdentity)
    {
        if (fixtureIdentity != StrictMathKatFixture.Identity)
        {
            throw new ArgumentException(
                "Strict scalar-semantics assessment has an unknown fixture identity.",
                nameof(fixtureIdentity)
            );
        }
    }
}
