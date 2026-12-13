using System;
using System.Globalization;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using Xunit;

namespace Kamerton.TestSupport.CompletedReset;

/// <summary>
/// The value domains of the shared completed-reset snapshot checks, run by each engine's test project: finite and
/// nonnegative payloads, cohort products in the closed unit interval, and the order and range of ledger entries.
/// </summary>
public sealed class CompletedResetSnapshotChecksTests
{
    private const int PositiveZero = 0x0000_0000;
    private const int NegativeZero = int.MinValue;
    private const int SmallestSubnormal = 0x0000_0001;
    private const int LargestSubnormal = 0x007F_FFFF;
    private const int SmallestNormal = 0x0080_0000;
    private const int One = 0x3F80_0000;
    private const int NextAboveOne = 0x3F80_0001;
    private const int NextBelowOne = 0x3F7F_FFFF;
    private const int MinusOne = unchecked((int)0xBF80_0000);
    private const int NegativeSubnormal = unchecked((int)0x8000_0001);
    private const int PositiveInfinity = 0x7F80_0000;
    private const int NegativeInfinity = unchecked((int)0xFF80_0000);
    private const int QuietNaN = 0x7FC0_0000;
    private const int NegativeNaN = unchecked((int)0xFFC0_0000);
    private const int SignalingNaN = 0x7F80_0001;
    private const int MaximumFinite = 0x7F7F_FFFF;

    private static readonly ModelConfiguration Model = new(
        inputWidth: 2,
        modelWidth: 2,
        intermediateWidth: 3,
        blockCount: 2,
        outputWidth: 2,
        outputBias: false,
        rmsEpsilon: 1.0E-6
    );

    /// <summary>Verifies finite values, and with the requirement nonnegative values, are admitted.</summary>
    [Theory]
    [InlineData(PositiveZero, false, Label = "positive-zero")]
    [InlineData(NegativeZero, false, Label = "negative-zero")]
    [InlineData(SmallestSubnormal, false, Label = "smallest-subnormal")]
    [InlineData(LargestSubnormal, false, Label = "largest-subnormal")]
    [InlineData(SmallestNormal, false, Label = "smallest-normal")]
    [InlineData(NegativeSubnormal, false, Label = "negative-subnormal")]
    [InlineData(MinusOne, false, Label = "minus-one")]
    [InlineData(MaximumFinite, false, Label = "maximum-finite")]
    [InlineData(PositiveZero, true, Label = "nonnegative-positive-zero")]
    [InlineData(NegativeZero, true, Label = "nonnegative-negative-zero")]
    [InlineData(SmallestSubnormal, true, Label = "nonnegative-subnormal")]
    [InlineData(One, true, Label = "nonnegative-one")]
    public void ShouldAdmitValueWhenItIsInsideTheFiniteDomain(int bits, bool requireNonnegative)
    {
        // Given: One binary32 bit image beside two clean values
        int[] payload = [One, bits, One];

        // When: The finite-domain check runs over the payload
        Exception? refusal = Record.Exception(() =>
            CompletedResetSnapshotChecks.RequireFinite(payload, requireNonnegative, "test")
        );

        // Then: Nothing is refused
        Assert.Null(refusal);
    }

    /// <summary>Verifies nonfinite values, and with the requirement values below zero, are refused.</summary>
    [Theory]
    [InlineData(PositiveInfinity, false, Label = "positive-infinity")]
    [InlineData(NegativeInfinity, false, Label = "negative-infinity")]
    [InlineData(QuietNaN, false, Label = "quiet-nan")]
    [InlineData(NegativeNaN, false, Label = "negative-nan")]
    [InlineData(SignalingNaN, false, Label = "signaling-nan")]
    [InlineData(NegativeSubnormal, true, Label = "nonnegative-negative-subnormal")]
    [InlineData(MinusOne, true, Label = "nonnegative-minus-one")]
    [InlineData(PositiveInfinity, true, Label = "nonnegative-positive-infinity")]
    [InlineData(QuietNaN, true, Label = "nonnegative-nan")]
    public void ShouldRefuseValueWhenItIsOutsideTheFiniteDomain(int bits, bool requireNonnegative)
    {
        // Given: One binary32 bit image beside two clean values
        int[] payload = [One, bits, One];

        // When: The finite-domain check runs over the payload
        DiagnosticException refusal = Assert.Throws<DiagnosticException>(() =>
            CompletedResetSnapshotChecks.RequireFinite(payload, requireNonnegative, "test")
        );

        // Then: The finite-domain rule is reported
        Assert.Equal(CompletedResetValidationRule.SnapshotFiniteDomain, refusal.CompletedResetRule);
    }

    /// <summary>
    /// Verifies cohort products on the closed unit interval are admitted, positive zero and one included.
    /// </summary>
    [Theory]
    [InlineData(PositiveZero, Label = "positive-zero")]
    [InlineData(SmallestSubnormal, Label = "smallest-subnormal")]
    [InlineData(LargestSubnormal, Label = "largest-subnormal")]
    [InlineData(SmallestNormal, Label = "smallest-normal")]
    [InlineData(NextBelowOne, Label = "next-below-one")]
    [InlineData(One, Label = "one")]
    public void ShouldAdmitProductWhenItIsInsideTheClosedUnitInterval(int bits)
    {
        // Given: One cohort product bit image beside two clean products
        int[] products = [One, bits, PositiveZero];

        // When: The product-domain check runs
        Exception? refusal = Record.Exception(() =>
            CompletedResetSnapshotChecks.RequireProductDomain(products, "test")
        );

        // Then: Nothing is refused
        Assert.Null(refusal);
    }

    /// <summary>
    /// Verifies cohort products outside the closed unit interval are refused, negative zero included.
    /// </summary>
    [Theory]
    [InlineData(NegativeZero, Label = "negative-zero")]
    [InlineData(NextAboveOne, Label = "next-above-one")]
    [InlineData(NegativeSubnormal, Label = "negative-subnormal")]
    [InlineData(MinusOne, Label = "minus-one")]
    [InlineData(MaximumFinite, Label = "maximum-finite")]
    [InlineData(PositiveInfinity, Label = "positive-infinity")]
    [InlineData(NegativeInfinity, Label = "negative-infinity")]
    [InlineData(QuietNaN, Label = "quiet-nan")]
    [InlineData(NegativeNaN, Label = "negative-nan")]
    [InlineData(SignalingNaN, Label = "signaling-nan")]
    public void ShouldRefuseProductWhenItIsOutsideTheClosedUnitInterval(int bits)
    {
        // Given: One cohort product bit image beside two clean products
        int[] products = [One, bits, PositiveZero];

        // When: The product-domain check runs
        DiagnosticException refusal = Assert.Throws<DiagnosticException>(() =>
            CompletedResetSnapshotChecks.RequireProductDomain(products, "test")
        );

        // Then: The finite-domain rule is reported
        Assert.Equal(CompletedResetValidationRule.SnapshotFiniteDomain, refusal.CompletedResetRule);
    }

    /// <summary>
    /// Verifies ordered, in-range ledger entries with generations from one to the maximum are admitted.
    /// </summary>
    [Theory]
    [InlineData("", Label = "empty")]
    [InlineData("0:0:1;0:2:1;1:1:2", Label = "ordered-across-blocks")]
    [InlineData("1:2:30023997", Label = "maximum-generation")]
    [InlineData("1:2:1", Label = "last-coordinate")]
    public void ShouldAdmitEntriesWhenLedgerIsOrderedAndInRange(string entries)
    {
        // Given: Ledger entries as block, intermediate index and reset generation
        CompletedResetLedgerEntrySnapshot[] ledger = ParseEntries(entries);

        // When: The ledger-entry check runs against a model of two blocks and three intermediate neurons
        Exception? refusal = Record.Exception(() =>
            CompletedResetSnapshotChecks.RequireLedgerEntries(Model, ledger, "test")
        );

        // Then: Nothing is refused
        Assert.Null(refusal);
    }

    /// <summary>Verifies tied, disordered or out-of-range ledger entries are refused.</summary>
    [Theory]
    [InlineData("0:0:30023998", Label = "generation-above-maximum")]
    [InlineData("0:0:0", Label = "generation-zero")]
    [InlineData("0:0:-1", Label = "negative-generation")]
    [InlineData("0:1:1;0:1:2", Label = "tie-on-coordinate")]
    [InlineData("0:2:1;0:1:1", Label = "intermediate-descends")]
    [InlineData("1:0:1;0:2:1", Label = "block-descends")]
    [InlineData("2:0:1", Label = "block-at-block-count")]
    [InlineData("0:3:1", Label = "intermediate-at-width")]
    [InlineData("-1:0:1", Label = "negative-block")]
    [InlineData("0:-1:1", Label = "negative-intermediate")]
    public void ShouldRefuseEntriesWhenLedgerIsDisorderedOrOutOfRange(string entries)
    {
        // Given: Ledger entries as block, intermediate index and reset generation
        CompletedResetLedgerEntrySnapshot[] ledger = ParseEntries(entries);

        // When: The ledger-entry check runs against a model of two blocks and three intermediate neurons
        DiagnosticException refusal = Assert.Throws<DiagnosticException>(() =>
            CompletedResetSnapshotChecks.RequireLedgerEntries(Model, ledger, "test")
        );

        // Then: The ledger-domain rule is reported
        Assert.Equal(CompletedResetValidationRule.LedgerDomain, refusal.CompletedResetRule);
    }

    private static CompletedResetLedgerEntrySnapshot[] ParseEntries(string entries)
    {
        return entries.Length == 0 ? [] : Array.ConvertAll(entries.Split(';'), static entry =>
            {
                string[] parts = entry.Split(':');
                return new CompletedResetLedgerEntrySnapshot(
                    int.Parse(parts[0], CultureInfo.InvariantCulture),
                    int.Parse(parts[1], CultureInfo.InvariantCulture),
                    int.Parse(parts[2], CultureInfo.InvariantCulture)
                );
            });
    }
}
