using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Tests.Capability;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>
/// Validates complete build-owned template expansion without numerical execution or a production fixture pin.
/// </summary>
public sealed class SelftestFixtureInventoryTests
{
    /// <summary>Parsed policy identity is cached per authenticated operation, not per entry.</summary>
    [Fact]
    public void ShouldReuseOneParsedPolicyWhenComparisonsRepeatAnAuthenticatedAsset()
    {
        // Given: one synthetic asset with many references and an operation-owned parsed-policy cache.
        JsonObject graph = SelftestInventoryTestData.Document()["route_templates"]![0]!["row"]![
            "comparison"
        ]!.AsObject();
        Dictionary<string, string> policies = [with(StringComparer.Ordinal)];
        Dictionary<string, byte[]> bytes = [with(StringComparer.Ordinal)];
        // When: the real validator consumes repeated comparison entries then the same expansion context.
        for (int call = 0; call < 2; call++)
        {
            SelftestComparisonRecords.Validate(
                JsonSerializer.SerializeToElement(graph),
                true,
                _ => SelftestInventoryTestData.Payload,
                bytes,
                policies
            );
        }
        // Then: one authenticated asset produces one reused parsed identity, with no global cache.
        Assert.Single(policies);
        Assert.Equal("TOL-001", policies[SelftestInventoryTestData.Digest]);
    }

    /// <summary>A correctly hashed asset cannot forge its embedded original-policy declaration.</summary>
    [Fact]
    public void ShouldRefuseOwningAssetWhenItsDeclaredDecisionDiffers()
    {
        // Given: a correct original row but independent, correctly hashed asset bytes claiming the judge.
        JsonObject graph = SelftestInventoryTestData.Document()["route_templates"]![0]!["row"]![
            "comparison"
        ]!.AsObject();
        JsonObject asset = JsonNode.Parse(SelftestInventoryTestData.Payload)!.AsObject();
        asset["payload"]!["tolerance_decision_id"] = "OTHER-001";
        byte[] wrong = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(asset.ToJsonString()));
        string digest = ProtocolJson.CanonicalSha256(wrong);
        JsonNode identity = graph["comparisons"]![0]!["tolerance_asset_identity"]!;
        identity["sha256"] = digest;
        identity["byte_count"] = wrong.Length.ToString(System.Globalization.CultureInfo.InvariantCulture);
        // When: the actual content reader authenticates the independently retained bytes.
        JsonException refusal = Assert.Throws<JsonException>(() =>
            SelftestComparisonRecords.Validate(JsonSerializer.SerializeToElement(graph), true, id =>
                id == digest ? wrong : SelftestInventoryTestData.Payload
            )
        );
        // Then: the owning-asset mismatch is refused before any declaration or numerical result.
        Assert.Contains("identity differs", refusal.Message, StringComparison.Ordinal);
    }

    /// <summary>Static policy fingerprints are not accepted as current comparison metadata.</summary>
    [Fact]
    public void ShouldRejectExtraDecisionFieldWhenComparisonCarriesAStaticPin()
    {
        // Given: a current semantic decision reference with an unexpected extra fingerprint.
        JsonObject document = SelftestInventoryTestData.Document();
        JsonNode entry = document["route_templates"]![0]!["row"]!["comparison"]!["comparisons"]![0]!;
        entry["tolerance_decision"]!["sha256"] = SelftestInventoryTestData.Digest;
        // When: the real inventory reader checks the closed shape.
        // Then: the unexpected static pin field is refused.
        Assert.Throws<JsonException>(() => SelftestInventoryTestData.Authenticate(document));
    }

    /// <summary>Exported payload bytes never expose the authenticated cache's mutable authority.</summary>
    [Fact]
    public void ShouldPreserveAuthenticatedCacheWhenCallerChangesReturnedBytes()
    {
        // Given: one authenticated synthetic inventory and its actual owned object.
        SelftestFixtureInventory inventory = SelftestInventoryTestData.Authenticate(
            SelftestInventoryTestData.Document()
        );
        byte[] exported = inventory.ReadObject(SelftestInventoryTestData.Digest);
        // When: a consumer corrupts the separately returned buffer.
        Array.Clear(exported);
        // Then: another read still returns the original authenticated bytes.
        Assert.Equal(SelftestInventoryTestData.Payload, inventory.ReadObject(SelftestInventoryTestData.Digest));
    }

    /// <summary>
    /// Repeated references retain one verified detached payload per call, not mutable provider buffers or repeated
    /// hashes.
    /// </summary>
    [Fact]
    public void ShouldReuseVerifiedOwnedPayloadWhenOneObjectHasManyIdentityReferences()
    {
        // Given: The existing synthetic inventory refers repeatedly to one authentic payload.
        JsonObject document = SelftestInventoryTestData.Document();
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(document.ToJsonString()));
        string digest = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes));
        byte[] providerBytes = (byte[])SelftestInventoryTestData.Payload.Clone();
        int calls = 0;
        byte[] Read(string identity)
        {
            Assert.Equal(SelftestInventoryTestData.Digest, identity);
            calls++;
            return providerBytes;
        }

        // When: One call authenticates every reference, then the provider mutates its original returned array.
        SelftestFixtureInventory inventory = SelftestFixtureInventory.Authenticate(
            bytes,
            (ulong)bytes.LongLength,
            digest,
            Read
        );
        providerBytes[0] ^= 1;
        DeclaredSelftestRoster roster = inventory.Expand(Routes(false));

        // Then: Stored authenticated bytes survive the mutation; a fresh call refuses the now-corrupt provider.
        Assert.Equal(1, calls);
        Assert.Equal(8, roster.Rows.GetArrayLength());
        Assert.Throws<JsonException>(() =>
            SelftestFixtureInventory.Authenticate(bytes, (ulong)bytes.LongLength, digest, Read)
        );
        Assert.Equal(2, calls);
    }

    /// <summary>Checks retained bytes are owned rather than borrowed from mutable callbacks.</summary>
    [Fact]
    public void ShouldKeepAuthenticatedObjectBytesWhenCallerMutatesItsInputBuffer()
    {
        // Given: A declared inventory whose callback returns one caller-owned mutable buffer
        JsonObject document = SelftestInventoryTestData.Document();
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(document.ToJsonString()));
        byte[] payload = (byte[])SelftestInventoryTestData.Payload.Clone();
        SelftestFixtureInventory inventory = SelftestFixtureInventory.Authenticate(
            bytes,
            checked((ulong)bytes.Length),
            ProtocolJson.CanonicalSha256(bytes),
            _ => payload
        );

        // When: The caller changes both original buffers after admission
        Array.Clear(payload);
        Array.Clear(bytes);

        // Then: Expansion uses the independently owned authenticated object image
        Assert.Equal(8, inventory.Expand(Routes(false)).Rows.GetArrayLength());
    }

    /// <summary>Checks no build can silently omit or substitute an admitted route.</summary>
    /// <param name="fault">One invalid engine-owned declaration.</param>
    [Theory]
    [InlineData("empty", Label = "empty")]
    [InlineData("duplicate", Label = "duplicate")]
    [InlineData("unsupported-dtype", Label = "unsupported-dtype")]
    public void ShouldRejectExpansionWhenBuildRouteDeclarationIsInvalid(string fault)
    {
        // Given: Valid templates but an invalid complete engine route declaration
        SelftestFixtureInventory inventory = SelftestInventoryTestData.Authenticate(
            SelftestInventoryTestData.Document()
        );
        ExecutionConfiguration[] routes = Routes(false);
        routes = fault switch
        {
            "empty" => [],
            "duplicate" => [routes[0], routes[0]],
            "unsupported-dtype" => [routes[0] with { ComputeDtype = "fp16" }],
            _ => throw new ArgumentException("Unknown route fault."),
        };

        // When: The build attempts full roster expansion
        Exception? error = Record.Exception(() => inventory.Expand(routes));

        // Then: Neither missing, duplicate nor unsupported route rows become a digest
        Assert.True(error is JsonException or ArgumentException);
    }

    /// <summary>Checks every complete route gets the retained graph and both-optimizer template.</summary>
    /// <param name="optimized">Whether the independently declared route identity belongs to dotnet_optimized.</param>
    [Theory]
    [InlineData(false, Label = "educational-routes")]
    [InlineData(true, Label = "optimized-routes")]
    public void ShouldExpandFullCanonicalRosterWhenAllDeclaredRoutesHaveTemplates(bool optimized)
    {
        // Given: Authenticated representation controls and two complete engine-owned execution identities
        JsonObject document = SelftestInventoryTestData.Document();
        SelftestFixtureInventory inventory = SelftestInventoryTestData.Authenticate(document);
        ExecutionConfiguration[] routes = Routes(optimized);

        // When: The build expands all admitted routes without running selftest
        DeclaredSelftestRoster roster = inventory.Expand(routes);

        // Then: Four common and four expanded rows bind complete routes and both optimizer variants
        Assert.Equal(8, roster.Rows.GetArrayLength());
        string[] names = [.. roster.Rows.EnumerateArray().Select(row => row.GetProperty("fixture_id").GetString()!)];
        Assert.Equal(names.Order(StringComparer.Ordinal), names);
        Assert.Equal(roster.Sha256, ProtocolJson.CanonicalSha256(Encoding.UTF8.GetBytes(roster.Rows.GetRawText())));
        foreach (ExecutionConfiguration route in routes)
        {
            string digest = ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(route));
            foreach (string kind in new[] { "graph_case1a_forward_backward", "optimizer_apply_kat" })
            {
                JsonElement row = roster
                    .Rows.EnumerateArray()
                    .Single(row => row.GetProperty("fixture_id").GetString() == kind + "__" + digest);
                JsonElement comparison = row.GetProperty("comparison");
                Assert.Equal(
                    JsonSerializer.Serialize(route),
                    JsonSerializer.Serialize(
                        JsonSerializer.Deserialize<ExecutionConfiguration>(comparison.GetProperty("admitted_route"))
                    )
                );
                if (kind == "optimizer_apply_kat")
                {
                    Assert.Equal(
                        ["adamw32", "hybrid_blockwise_adamw8bit"],
                        comparison
                            .GetProperty("variants")
                            .EnumerateArray()
                            .Select(variant => variant.GetProperty("optimizer_variant").GetString())
                    );
                    Assert.All(comparison.GetProperty("variants").EnumerateArray(), variant =>
                        Assert.Equal(4, variant.GetProperty("steps").GetArrayLength())
                    );
                }
            }
        }
        Assert.Equal(roster.Sha256, inventory.Expand([.. routes.Reverse()]).Sha256);
    }

    /// <summary>Checks adjacent semantic faults survive rehashing and fail the typed inventory admission.</summary>
    /// <param name="fault">One malformed or contradictory declaration.</param>
    [Theory]
    [InlineData("generation", Label = "generation")]
    [InlineData("template-order", Label = "template-order")]
    [InlineData("template-input", Label = "template-input")]
    [InlineData("template-purpose", Label = "template-purpose")]
    [InlineData("graph-empty", Label = "graph-empty")]
    [InlineData("graph-phase", Label = "graph-phase")]
    [InlineData("graph-tolerance", Label = "graph-tolerance")]
    [InlineData("graph-length", Label = "graph-length")]
    [InlineData("graph-duplicate", Label = "graph-duplicate")]
    [InlineData("optimizer-variant", Label = "optimizer-variant")]
    [InlineData("optimizer-step", Label = "optimizer-step")]
    [InlineData("optimizer-group", Label = "optimizer-group")]
    [InlineData("optimizer-count", Label = "optimizer-count")]
    [InlineData("optimizer-state", Label = "optimizer-state")]
    public void ShouldRejectInventoryWhenARequiredTemplateBindingDiffers(string fault)
    {
        // Given: A correctly rehashed synthetic inventory with one mutated field
        JsonObject document = SelftestInventoryTestData.Document();
        SelftestInventoryMutations.Mutate(document, fault);

        // When: Authentication checks the closed declarations and retained bytes
        Exception? error = Record.Exception(() => SelftestInventoryTestData.Authenticate(document));

        // Then: No incomplete template or inconsistent generation becomes an admitted inventory
        Assert.IsType<JsonException>(error);
    }

    private static ExecutionConfiguration[] Routes(bool optimized)
    {
        ExecutionConfiguration fp32 = ProtocolJson
            .DeserializeRequest(Encoding.UTF8.GetBytes(CapabilityQueryTestContext.RequestJson))
            .RequestedExecution;
        if (optimized)
        {
            fp32 = fp32 with
            {
                EngineId = "dotnet_optimized",
                BackendId = "cpu_simd",
                ProviderId = "project_owned_simd",
                ConfigurationId = "dotnet_optimized_cpu_simd_fp32",
            };
        }
        return
        [
            fp32,
            fp32 with
            {
                ComputeDtype = "bf16",
                StorageDtype = "bf16",
                ConfigurationId = fp32.ConfigurationId.Replace("fp32", "bf16", StringComparison.Ordinal),
            },
        ];
    }
}
