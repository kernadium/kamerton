using System;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Educational.Runner.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TestSupport.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Verifies content-keyed selftest caches reuse immutable reads while preserving refusal paths.</summary>
public sealed class SelftestCacheIntegrityTests
{
    /// <summary>
    /// Embedded inventory reads reuse the authenticated assembly instance and never bypass custom readers.
    /// </summary>
    [Fact]
    public void ShouldReuseEmbeddedInventoryAndBypassCacheWhenCustomReaderIsSupplied()
    {
        // Given: the production engine assembly with embedded resources and a custom fault-injecting reader.
        Assembly owner = typeof(EducationalSelftestOperation).Assembly;
        int customCalls = 0;

        // When: the embedded inventory is read twice directly and once with a custom reader.
        SelftestFixtureInventory first = DeclaredSelftestRoster.ReadEmbeddedInventory(owner);
        SelftestFixtureInventory second = DeclaredSelftestRoster.ReadEmbeddedInventory(owner);
        IOException error = Assert.Throws<IOException>(() => DeclaredSelftestRoster.ReadEmbeddedInventory(owner, _ =>
            {
                customCalls++;
                throw new IOException("Fault-injected resource reader refusal.");
            }));

        // Then: direct reads reuse the same authenticated inventory while the custom reader runs uncached.
        Assert.Same(first, second);
        Assert.Equal(1, customCalls);
        Assert.Contains("Fault-injected", error.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Graph tolerance caching keys on actual payload bytes and metadata while refusing mutated artifacts.
    /// </summary>
    [Fact]
    public void ShouldReuseGraphTolerancePlanWhenContentMatchesAndRefuseMutatedArtifact()
    {
        // Given: an authenticated retained graph tolerance artifact plus noncanonical and wrong-contract variants.
        (string manifestDigest, byte[] manifestBytes) = GraphSelftestFixture.ReadCase1a(bfloat16: false);
        RetainedSelftestCase fixture = RetainedSelftestCase.Authenticate(
            manifestBytes,
            (ulong)manifestBytes.LongLength,
            manifestDigest,
            SelftestFixtureInventory.Current.ReadObject
        );
        RetainedSelftestArtifact artifact = fixture.ReadArtifact(
            "phase01_forward_tolerance",
            "kamerton:tolerance:1.0",
            "application/json"
        );
        ComparisonSequence<string> sites = RetainedGraphComparison.Sites(fixture, forward: true);
        RetainedSelftestArtifact noncanonical = WithBytes(artifact, [.. artifact.CopyBytes(), (byte)'\n']);
        RetainedSelftestArtifact wrongContract = new(
            artifact.Identity with
            {
                ContractId = ProtocolConstants.ContractId,
            },
            artifact.CopyBytes()
        );

        // When: the authentic artifact is parsed twice, followed by noncanonical and wrong-contract mutations.
        RetainedTolerancePlan first = RetainedTolerancePlan.Graph(artifact, "canonical_forward_v1", "fp32", sites);
        RetainedTolerancePlan second = RetainedTolerancePlan.Graph(artifact, "canonical_forward_v1", "fp32", sites);
        JsonException noncanonicalError = Assert.Throws<JsonException>(() =>
            RetainedTolerancePlan.Graph(noncanonical, "canonical_forward_v1", "fp32", sites)
        );
        JsonException contractError = Assert.Throws<JsonException>(() =>
            RetainedTolerancePlan.Graph(wrongContract, "canonical_forward_v1", "fp32", sites)
        );

        // Then: identical content reuses the immutable plan while both mutations remain strictly refused.
        Assert.Same(first, second);
        Assert.Contains("canonical", noncanonicalError.Message, StringComparison.Ordinal);
        Assert.Contains("tolerance artifact", contractError.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Optimizer tolerance caching keys on actual payload bytes while refusing noncanonical mutations.
    /// </summary>
    [Fact]
    public void ShouldReuseOptimizerTolerancePlanWhenContentMatchesAndRefuseMutatedArtifact()
    {
        // Given: an authenticated retained optimizer tolerance artifact and a noncanonical trailing-newline variant.
        RetainedSelftestCase fixture = OptimizerSelftestFixture.ReadCase(bfloat16: false, hybrid: false);
        RetainedSelftestArtifact artifact = fixture.ReadArtifact(
            "apply01_optimizer_tolerance",
            "kamerton:tolerance:1.0",
            "application/json"
        );
        RetainedSelftestArtifact noncanonical = WithBytes(artifact, [.. artifact.CopyBytes(), (byte)'\n']);

        // When: the authentic artifact is parsed twice, followed by the noncanonical variant.
        RetainedTolerancePlan first = RetainedTolerancePlan.Optimizer(artifact);
        RetainedTolerancePlan second = RetainedTolerancePlan.Optimizer(artifact);
        JsonException noncanonicalError = Assert.Throws<JsonException>(() =>
            RetainedTolerancePlan.Optimizer(noncanonical)
        );

        // Then: identical content reuses the immutable plan while mutated bytes fail canonical verification.
        Assert.Same(first, second);
        Assert.Contains("canonical", noncanonicalError.Message, StringComparison.Ordinal);
    }

    private static RetainedSelftestArtifact WithBytes(RetainedSelftestArtifact source, byte[] bytes)
    {
        return new(
            source.Identity with
            {
                ByteCount = bytes.LongLength.ToString(CultureInfo.InvariantCulture),
                Sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes)),
            },
            bytes
        );
    }
}
