using System;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Inventory completeness and external payload authentication are independent obligations.</summary>
public sealed class CurrentSelftestGenerationTests
{
    /// <summary>Consumers select current cases by meaning while retaining runtime payload authentication.</summary>
    /// <param name="numericMode">The declared compute storage dtype.</param>
    [Theory]
    [InlineData("bf16", Label = "current-bf16-case")]
    [InlineData("fp32", Label = "current-fp32-case")]
    public void ShouldSelectCurrentCaseWhenRosterAndNumericModeAreDeclared(string numericMode)
    {
        // Given: the actual generated inventory embedded by the ordinary build.
        SelftestFixtureInventory inventory = SelftestFixtureInventory.Current;
        // When: a consumer follows the suite's semantic case reference.
        RetainedSelftestArtifact manifest = inventory.ReadCaseManifest("1a", numericMode);
        RetainedSelftestCase fixture = RetainedSelftestCase.Authenticate(
            manifest.CopyBytes(),
            manifest.ByteCount,
            manifest.Identity.Sha256,
            inventory.ReadObject
        );
        // Then: selected metadata and physical bytes agree without a literal corpus locator.
        Assert.Equal(numericMode, fixture.NumericMode);
        Assert.Equal("benign_mse_output_bias", fixture.VariantId);
        Assert.NotEmpty(fixture.ComparisonSites);
    }

    /// <summary>Unknown semantic selectors cannot borrow a different retained input.</summary>
    /// <param name="common">Whether the selector addresses a common row rather than a scenario.</param>
    [Theory]
    [InlineData(true, Label = "missing-common-purpose")]
    [InlineData(false, Label = "missing-scenario")]
    public void ShouldRefuseSelectionWhenSemanticIdentityIsAbsent(bool common)
    {
        // Given: an existing complete inventory and an independently unknown selector.
        SelftestFixtureInventory inventory = SelftestFixtureInventory.Current;
        // When: the real semantic selector is called.
        JsonException error = Assert.Throws<JsonException>(() =>
        {
            _ = common
                ? inventory.ReadCommonInput("unknown_fixture")
                : inventory.ReadCaseManifest("unknown_scenario", "bf16");
        });
        // Then: there is no first-match or old-fingerprint fallback, and the failure explains the remedy.
        Assert.Contains("exactly one", error.Message, StringComparison.Ordinal);
        Assert.Contains("do not restore literal hashes", error.Message, StringComparison.Ordinal);
        Assert.Contains("non-waivable", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Generator metadata alone cannot stand in for a complete artifact inventory.</summary>
    [Fact]
    public void ShouldRequireArtifactsWhenGenerationMetadataIsValid()
    {
        // Given: valid metadata but an empty artifact inventory.
        byte[] payload = CurrentGenerationTestSupport.Bytes(
            CurrentGenerationTestSupport.Inventory(CurrentGenerationTestSupport.Current())
        );
        // When: the real entrypoint reads the correctly authenticated envelope.
        JsonException refusal = Assert.Throws<JsonException>(() =>
            SelftestFixtureInventory.Authenticate(
                payload,
                checked((ulong)payload.LongLength),
                ProtocolJson.CanonicalSha256(payload),
                _ => throw new IOException("No empty-inventory object read is permitted.")
            )
        );
        // Then: metadata cannot manufacture corpus completeness.
        Assert.Contains("artifact inventory", refusal.Message, StringComparison.Ordinal);
    }

    /// <summary>Current metadata never substitutes for the exact canonical outer artifact identity.</summary>
    /// <param name="fault">The independently changed outer authentication input.</param>
    [Theory]
    [InlineData("length", Label = "wrong-length")]
    [InlineData("digest", Label = "wrong-digest")]
    [InlineData("canonical", Label = "noncanonical-bytes")]
    public void ShouldRefuseInventoryWhenItsOuterArtifactAuthenticationFails(string fault)
    {
        // Given: Authored current metadata with one incorrect external identity or noncanonical encoding.
        byte[] payload = CurrentGenerationTestSupport.Bytes(
            CurrentGenerationTestSupport.Inventory(CurrentGenerationTestSupport.Current())
        );
        if (fault == "canonical")
        {
            payload = [.. payload, (byte)'\n'];
        }
        ulong length = checked((ulong)payload.LongLength + (fault == "length" ? 1UL : 0UL));
        string digest = fault == "digest" ? new string('0', 64) : Convert.ToHexStringLower(SHA256.HashData(payload));
        // When: The actual sole inventory entrypoint is called, through the current entrypoint.
        // Then: It refuses before any object provider is consulted.
        Assert.Throws<JsonException>(() =>
            SelftestFixtureInventory.Authenticate(payload, length, digest, _ =>
                throw new IOException("No unauthenticated object read is permitted.")
            )
        );
    }
}
