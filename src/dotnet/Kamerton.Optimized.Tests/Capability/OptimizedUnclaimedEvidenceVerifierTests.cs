using System;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner.Capability;
using Xunit;

namespace Kamerton.Optimized.Tests.Capability;

/// <summary>Negative joins for retained unknown answers and their missing-proof reasons.</summary>
public sealed class OptimizedUnclaimedEvidenceVerifierTests
{
    /// <summary>Planted malformed unknowns must fail their retained-answer and missing-proof join.</summary>
    [Theory]
    [InlineData("boolean-answer", Label = "boolean-retained-answer")]
    [InlineData("foreign-answer", Label = "foreign-retained-answer")]
    [InlineData("unexpected-proof", Label = "unexpected-boolean-proof")]
    [InlineData("null-reason", Label = "null-missing-proof")]
    [InlineData("empty-reason", Label = "empty-missing-proof")]
    public void ShouldRejectUnclaimedEvidenceWhenTheJoinIsMutatedBeyondConstruction(string mutation)
    {
        // Given: Actual dotnet_optimized unknown BF16 acceleration evidence and a verified positive control.
        OptimizedCapabilityVerifierFixture fixture = new();
        fixture.Verify(fixture.Result);
        JsonObject evidence = JsonNode.Parse(fixture.EvidenceBytes)!.AsObject();
        switch (mutation)
        {
            case "boolean-answer":
                evidence["dtype_predicates"]![0]!["library_accelerated"] = JsonValue.Create(false);
                break;
            case "foreign-answer":
                evidence["dtype_predicates"]![0]!["library_accelerated"] = JsonValue.Create("unavailable");
                break;
        }

        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(evidence.ToJsonString()));
        ArtifactReference artifact = new(
            fixture.Artifact.Name,
            fixture.Artifact.ContractId,
            fixture.Artifact.MediaType,
            fixture.Artifact.Path,
            bytes.Length.ToString(CultureInfo.InvariantCulture),
            Convert.ToHexStringLower(SHA256.HashData(bytes))
        );
        CapabilitiesResult result = new OptimizedCapabilityResultComposer(
            fixture.Assessment,
            artifact,
            fixture.ProducerArgv,
            OptimizedCapabilityVerifierFixture.ProducerIdentity
        ).Compose(OptimizedCapabilityVerifierFixture.ProducerIdentity, []);
        CapabilityPredicateRow row = result.PredicateRows.First(item => item.PredicateValue.IsNotClaimed);
        switch (mutation)
        {
            case "unexpected-proof":
                CapabilityEvidenceReference? booleanProof = result
                    .PredicateRows.First(item => !item.PredicateValue.IsNotClaimed)
                    .EvidenceReference;
                typeof(CapabilityPredicateRow)
                    .GetField("<EvidenceReference>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)!
                    .SetValue(row, booleanProof);
                break;
            case "null-reason":
                typeof(CapabilityPredicateRow)
                    .GetField("<MissingProof>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)!
                    .SetValue(row, null);
                break;
            case "empty-reason":
                typeof(CapabilityPredicateRow)
                    .GetField("<MissingProof>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)!
                    .SetValue(row, string.Empty);
                break;
        }

        // When: The native verifier checks reauthenticated evidence and a post-constructor mutation.
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
            OptimizedCapabilityEvidenceVerifier.Verify(
                bytes,
                artifact,
                result,
                fixture.Assessment,
                fixture.ProducerArgv,
                OptimizedCapabilityVerifierFixture.ProducerIdentity
            )
        );
        // Then: The not_claimed rejection fires rather than an artifact or observation guard.
        Assert.Equal(
            "Unclaimed optimized capability does not join its missing proof and retained answer.",
            failure.Message
        );
    }
}
