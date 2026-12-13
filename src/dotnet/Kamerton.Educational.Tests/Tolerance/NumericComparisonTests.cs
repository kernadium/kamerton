using System;
using System.Collections.Generic;
using Kamerton.Diagnostics;
using Xunit;

namespace Kamerton.Educational.Tests.Tolerance;

/// <summary>Independent source cross-checks of the existing canonical comparator boundary cases.</summary>
public sealed class NumericComparisonTests
{
    /// <summary>Matches the canonical one-binary64-step normwise boundary case.</summary>
    [Fact]
    public void ShouldDistinguishNormwiseBoundaryWhenCandidateMovesOneBinary64Step()
    {
        // Given: a zero reference and candidates exactly at and just above one absolute unit
        // When: both candidates cross the same selected predicate
        NumericComparisonDiagnostic at = NumericComparison.Evaluate("tensor", [0], [1], 1, null);
        NumericComparisonDiagnostic above = NumericComparison.Evaluate("tensor", [0], [Math.BitIncrement(1)], 1, null);

        // Then: the boundary passes and the immediate successor has the precise failure
        Assert.True(at.Passed);
        Assert.False(above.Passed);
        Assert.Equal(["normwise_limit"], above.FailureReasonIds);
        Assert.Equal(0, above.FirstViolatingFlatIndex);
        Assert.Null(at.Norms.RelativeLimit);
        Assert.Null(at.BFloat16);
    }

    /// <summary>Matches the canonical independent mismatch-count and code-distance cases.</summary>
    [Fact]
    public void ShouldApplyIndependentBfloat16RailsWhenCountAndDistanceFailSeparately()
    {
        // Given: the selected two-element gate permitting one mismatch and distance two
        // When: separate candidates exceed each rail
        NumericComparisonDiagnostic count = Bfloat16([0x3f81, 0x3f81], 1, []);
        NumericComparisonDiagnostic rail = Bfloat16([0x3f83, 0x3f80], 1, []);

        // Then: each independent diagnostic retains the canonical failure and first index
        Assert.Equal(["bf16_mismatch_count"], count.FailureReasonIds);
        Assert.Equal(2, count.BFloat16!.MismatchCount);
        Assert.Equal(1UL, count.BFloat16.PermittedMismatchCount);
        Assert.Contains("bf16_non_exempt_code_distance", rail.FailureReasonIds);
        Assert.Equal(3, rail.BFloat16!.MaximumNonexemptCodeDistance);
        Assert.Equal(0, rail.FirstViolatingFlatIndex);
    }

    /// <summary>Matches cancellation exemption: it cannot exempt mismatch count or the numerical norm.</summary>
    [Fact]
    public void ShouldExemptOnlyDistanceRailWhenCountAndNormwiseRemainBinding()
    {
        // Given: both positions are cancellation-exempt, but the mismatch allowance remains one
        // When: one and then two codes differ
        NumericComparisonDiagnostic one = Bfloat16([0x3f83, 0x3f80], 1, [0, 1]);
        NumericComparisonDiagnostic two = Bfloat16([0x3f83, 0x3f83], 1, [0, 1]);
        NumericComparisonDiagnostic norm = Bfloat16([0x3f83, 0x3f80], 0, [0, 1]);

        // Then: only the distance rail is exempt; neither count nor norm is rescued
        Assert.True(one.Passed);
        Assert.Equal(0, one.BFloat16!.MaximumNonexemptCodeDistance);
        Assert.Equal(["bf16_mismatch_count"], two.FailureReasonIds);
        Assert.Equal(["normwise_limit"], norm.FailureReasonIds);
    }

    /// <summary>Retains nonfinite candidate diagnostics and first-index precedence over the bf16 rail.</summary>
    [Fact]
    public void ShouldRetainNonfiniteDiagnosticsWhenBfloat16CandidateContainsInfinity()
    {
        // Given: one retained golden pair and a candidate infinity code
        // When: the candidate reaches the selected predicate
        NumericComparisonDiagnostic result = Bfloat16([0x7f80, 0x3f80], 1, []);

        // Then: the result fails without suppressing either nonfinite or discrete evidence
        Assert.False(result.Passed);
        Assert.Equal(["nonfinite_candidate", "bf16_non_exempt_code_distance"], result.FailureReasonIds);
        Assert.Equal(0, result.FirstViolatingFlatIndex);
        Assert.Equal(double.PositiveInfinity, result.Norms.ErrorNorm);
        Assert.Equal(double.PositiveInfinity, result.Norms.MaximumFiniteRelativeError);
    }

    /// <summary>
    /// Raw signed-zero disagreement is a mismatch even though ordered-code distance and numeric error are zero.
    /// </summary>
    [Fact]
    public void ShouldCountSignedZeroDisagreementWhenDiscreteCodeDistanceIsZero()
    {
        // Given: numerically equal zeroes with different retained bf16 raw codes
        BFloat16ComparisonInput gate = new(
            new ComparisonSequence<ushort>([0]),
            new ComparisonSequence<ushort>([0x8000]),
            0,
            2,
            new ComparisonSequence<int>([])
        );

        // When: the discrete and numerical predicates are independently evaluated
        NumericComparisonDiagnostic result = NumericComparison.Evaluate("zero", [0], [-0.0], 0, null, gate);

        // Then: mismatch count still fails, without inventing nonzero numerical or distance error
        Assert.Equal(["bf16_mismatch_count"], result.FailureReasonIds);
        Assert.Equal(0, result.BFloat16!.MaximumNonexemptCodeDistance);
        Assert.Equal(0, result.Norms.ErrorNorm);
    }

    /// <summary>Uses the directed relative product and preserves an explicitly present zero limit.</summary>
    [Fact]
    public void ShouldPreserveOptionalRelativeLimitWhenAbsentOrExplicitlyZero()
    {
        // Given: the same identified tensor with absent and present-zero relative bounds
        // When: result records retain the selected bound semantics
        NumericComparisonDiagnostic absent = NumericComparison.Evaluate("tensor", [1], [1], 0, null);
        NumericComparisonDiagnostic zero = NumericComparison.Evaluate("tensor", [1], [1], 0, 0);

        // Then: absence is not conflated with zero and reconstructed records compare structurally
        Assert.Null(absent.Norms.RelativeLimit);
        Assert.Equal(0, zero.Norms.RelativeLimit);
        Assert.NotEqual(absent, zero);
        Assert.Equal(absent, NumericComparison.Evaluate("tensor", [1], [1], 0, null));
        Assert.Equal(absent.GetHashCode(), NumericComparison.Evaluate("tensor", [1], [1], 0, null).GetHashCode());
    }

    /// <summary>Rejects nonfinite goldens and malformed code/gate metadata before claiming a verdict.</summary>
    [Fact]
    public void ShouldRejectInvalidEvidenceWhenGoldenOrDiscreteMetadataViolatesContract()
    {
        // Given: values outside the finite golden and complete discrete metadata contract
        BFloat16ComparisonInput missing = new(
            new ComparisonSequence<ushort>([0]),
            new ComparisonSequence<ushort>([]),
            0,
            2,
            new ComparisonSequence<int>([])
        );

        // When: the ordinary operation receives the supplied control.
        // Then: invalid evidence is explicitly refused
        Assert.Throws<ArgumentException>(() => NumericComparison.Evaluate("tensor", [double.NaN], [0], 0, null));
        Assert.Throws<ArgumentException>(() => NumericComparison.Evaluate("tensor", [0], [0], 0, null, missing));
        Assert.Throws<ArgumentException>(() => NumericComparison.Evaluate("tensor", [0], [0], 0, -1));
    }

    private static NumericComparisonDiagnostic Bfloat16(ushort[] candidate, double absoluteLimit, int[] exempt)
    {
        ushort[] golden = [0x3f80, 0x3f80];
        List<double> values = [];
        foreach (ushort code in candidate)
        {
            values.Add(BitConverter.UInt32BitsToSingle((uint)code << 16));
        }
        BFloat16ComparisonInput gate = new(
            new ComparisonSequence<ushort>(golden),
            new ComparisonSequence<ushort>(candidate),
            1,
            2,
            new ComparisonSequence<int>(exempt)
        );
        return NumericComparison.Evaluate("tensor", [1, 1], [.. values], absoluteLimit, null, gate);
    }
}
