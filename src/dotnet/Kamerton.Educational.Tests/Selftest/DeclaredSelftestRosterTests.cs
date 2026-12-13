using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Tests.Capability;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Checks declaration authentication with synthetic controls, never shipped selftest evidence.</summary>
public sealed class DeclaredSelftestRosterTests
{
    /// <summary>The shipped owner admits the exact current resources without a test-reader adapter.</summary>
    [Fact]
    public void ShouldAuthenticateRealDeclarationWhenRegisteredBuildResourcesAreRead()
    {
        // Given: the registered educational build and its two admitted routes.
        System.Reflection.Assembly owner =
            typeof(Kamerton.Educational.Runner.Selftest.EducationalSelftestOperation).Assembly;
        // When: the production reader resolves and authenticates the complete shipped resource closure.
        DeclaredSelftestRoster roster = DeclaredSelftestRoster.ReadEmbedded(owner, Routes());
        // Then: both numerical route pairs and all common rows are retained in the real declaration.
        Assert.Equal(8, roster.Fixtures.Count);
    }

    /// <summary>Checks exact full-array hashing without executing any fixture.</summary>
    [Fact]
    public void ShouldBindExactCanonicalDeclarationWhenEveryRetainedPayloadAuthenticates()
    {
        // Given: Explicit synthetic controls covering both complete educational routes
        JsonArray rows = CreateRows();
        byte[] canonical = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(rows.ToJsonString()));

        // When: Authentication reads retained payload bytes, without a numerical operation
        DeclaredSelftestRoster roster = Authenticate(canonical);

        // Then: The digest binds the full declaration, not an execution verdict
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(canonical)), roster.Sha256);
    }

    /// <summary>Checks closed shape, complete coverage, ordering and retained identities.</summary>
    /// <param name="mutation">One independent declaration defect.</param>
    [Theory]
    [InlineData("empty", Label = "empty")]
    [InlineData("missing-route", Label = "missing-route")]
    [InlineData("duplicate", Label = "duplicate")]
    [InlineData("invented-id", Label = "invented-id")]
    [InlineData("reordered", Label = "reordered")]
    [InlineData("numeric-id", Label = "numeric-id")]
    [InlineData("unknown-field", Label = "unknown-field")]
    [InlineData("wrong-input", Label = "wrong-input")]
    [InlineData("wrong-expected", Label = "wrong-expected")]
    public void ShouldRejectDeclarationWhenAnAuthenticationInvariantDiffers(string mutation)
    {
        // Given: A complete synthetic declaration with exactly one corrupted invariant
        JsonArray rows = CreateRows();
        switch (mutation)
        {
            case "empty":
                rows.Clear();
                break;
            case "missing-route":
                rows.RemoveAt(rows.Count - 1);
                break;
            case "duplicate":
                rows.Add(rows[0]!.DeepClone());
                break;
            case "invented-id":
                rows[0]!["fixture_id"] = "diagnostic_only";
                break;
            case "reordered":
                rows = [.. rows.Reverse().Select(row => row!.DeepClone())];
                break;
            case "numeric-id":
                rows[0]!["fixture_id"] = 1;
                break;
            case "unknown-field":
                rows[0]!["unknown"] = true;
                break;
            case "wrong-input":
                rows[0]!["input_sha256"] = new string('0', 64);
                break;
            case "wrong-expected":
                rows[0]!["comparison"]!["expected_sha256"] = new string('0', 64);
                break;
            default:
                throw new ArgumentException("Unknown mutation.");
        }
        byte[] canonical = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(rows.ToJsonString()));

        // When: The build-owned declaration is authenticated
        Exception? error = Record.Exception(() => Authenticate(canonical));

        // Then: No authenticated roster can be obtained from malformed or contradictory data
        Assert.NotNull(error);
        Assert.IsType<JsonException>(error);
    }

    /// <summary>Checks single-pack rule_id declarations are rejected by the closed comparison schema.</summary>
    [Fact]
    public void ShouldRejectSinglePackNumericalDeclarationWhenSchemaIsClosed()
    {
        // Given: A synthetic numerical comparison with independently retained identity controls
        JsonArray rows = CreateRows();
        string selectedId =
            "graph_case1a_forward_backward__"
            + ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(Route()));
        JsonObject row = rows.Single(value => value!["fixture_id"]!.GetValue<string>() == selectedId)!.AsObject();
        JsonObject identity = new()
        {
            ["name"] = "synthetic_control",
            ["contract_id"] = ProtocolConstants.ContractId,
            ["media_type"] = "application/octet-stream",
            ["byte_count"] = "24",
            ["sha256"] = row["input_sha256"]!.DeepClone(),
        };
        JsonObject comparison = new()
        {
            ["kind"] = "numerical",
            ["expected_tensor_identity"] = identity,
            ["retained_tolerance_asset_identity"] = identity.DeepClone(),
            ["rule_id"] = "synthetic_rule",
            ["admitted_route"] = JsonSerializer.SerializeToNode(Route()),
        };
        row["comparison"] = comparison;

        // When: The exact canonical declaration is authenticated without comparing numerical values
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(rows.ToJsonString()));
        Exception? error = Record.Exception(() => Authenticate(bytes));

        // Then: A binding defect cannot yield an authenticated declaration or an execution verdict
        Assert.IsType<JsonException>(error);
    }

    /// <summary>Each numerical mutation starts with an admitted current-format control.</summary>
    /// <param name="mutation">The independent invalid comparison member.</param>
    /// <param name="reason">Its specific retained rejection.</param>
    [Theory]
    [InlineData("route", "selftest admitted route", Label = "foreign-admitted-route")]
    [InlineData("length", "retained object identity", Label = "wrong-pack-extent")]
    [InlineData(
        "decision",
        "Selftest identity differs from its retained declaration.",
        Label = "wrong-tolerance-decision"
    )]
    [InlineData("kind", "incompatible comparison kind", Label = "wrong-comparison-kind")]
    public void ShouldRejectCurrentNumericalDeclarationWhenOneBindingDiffers(string mutation, string reason)
    {
        // Given: an accepted control followed by one independent comparison mutation.
        JsonArray rows = CreateRows();
        JsonObject comparison = rows.First(row =>
            row!["purpose"]!.GetValue<string>() == "graph_case1a_forward_backward"
        )!["comparison"]!.AsObject();
        switch (mutation)
        {
            case "route":
                comparison["admitted_route"]!["device_id"] = "foreign_cpu";
                break;
            case "length":
                comparison["comparisons"]![0]!["expected_pack_identity"]!["byte_count"] = "1";
                break;
            case "decision":
                comparison["comparisons"]![0]!["tolerance_decision"]!["decision_id"] = "TOL-002";
                break;
            case "kind":
                comparison["kind"] = "digest_only";
                break;
            default:
                throw new ArgumentException("Unknown numerical binding mutation.");
        }
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(rows.ToJsonString()));
        // When: the production declaration validator checks the mutated current shape.
        JsonException error = Assert.Throws<JsonException>(() => Authenticate(bytes));
        // Then: the intended rule fires, rather than a schema-shape rejection.
        Assert.Contains(reason, error.ToString(), StringComparison.Ordinal);
    }

    /// <summary>Checks that the hash never silently strips an unauthorized trailing newline.</summary>
    [Fact]
    public void ShouldRejectNoncanonicalBytesWhenDeclarationHasTrailingNewline()
    {
        // Given: A valid declaration followed by a newline outside its canonical bytes
        byte[] canonical = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(CreateRows().ToJsonString()));

        // When: Authentication sees the exact retained bytes
        JsonException error = Assert.Throws<JsonException>(() => Authenticate([.. canonical, (byte)'\n']));

        // Then: The declaration must retain exactly the bytes named by its digest
        Assert.Contains("canonical", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Checks a resource-less owner cannot acquire the restored production inventory.</summary>
    [Fact]
    public void ShouldRefuseBuildAdmissionWhenAssemblyHasNoRetainedInventory()
    {
        // Given: This test assembly deliberately ships no production selftest inventory.
        System.Reflection.Assembly owner = typeof(DeclaredSelftestRosterTests).Assembly;
        ExecutionConfiguration[] routes = [Route()];

        // When: The production reader authenticates that resource-less owner.
        IOException error = Assert.Throws<IOException>(() => DeclaredSelftestRoster.ReadEmbedded(owner, routes));

        // Then: Missing evidence remains absent, not a synthetic successful declaration.
        Assert.Contains("not retained", error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain(owner.GetManifestResourceNames(), name =>
            name.EndsWith(".Selftest.Inventory", StringComparison.Ordinal)
        );
    }

    internal static DeclaredSelftestRoster CreateAuthenticatedControl()
    {
        return SelftestInventoryTestData.Authenticate(SelftestInventoryTestData.Document()).Expand(Routes());
    }

    /// <summary>Checks a valid common inventory cannot become a complete capability roster.</summary>
    [Fact]
    public void ShouldRefuseFullAdmissionWhenOnlyCommonObjectsAuthenticate()
    {
        // Given: Only the shared four common records, not either route-specific pair
        JsonArray rows =
        [
            .. CreateRows()
                .Where(row => !row!["fixture_id"]!.GetValue<string>().Contains("__", StringComparison.Ordinal))
                .Select(row => row!.DeepClone()),
        ];
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(rows.ToJsonString()));

        // When: The shared common-object consumer authenticates the same retained controls
        DeclaredSelftestRoster.ValidateCommonRows(bytes, _ => SelftestInventoryTestData.Payload);

        // Then: Full engine admission still refuses every missing route-specific record
        Assert.Throws<JsonException>(() => Authenticate(bytes));
    }

    /// <summary>Checks the shared manifest's fixed common identities cannot be relabeled.</summary>
    /// <param name="field">The required identity member.</param>
    /// <param name="replacement">A well-formed but incompatible value.</param>
    [Theory]
    [InlineData("purpose", "synthetic_alias", Label = "common-purpose")]
    [InlineData("contract_id", "kamerton:engine_protocol:1.0", Label = "common-contract")]
    public void ShouldRejectCommonIdentityWhenItDiffersFromSharedManifestDefinition(string field, string replacement)
    {
        // Given: A complete control roster whose scalar row has one relabeled identity
        JsonArray rows = CreateRows();
        rows[0]![field] = replacement;
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(rows.ToJsonString()));

        // When: The same-language reader checks common records before admitting their payloads
        JsonException error = Assert.Throws<JsonException>(() => Authenticate(bytes));

        // Then: A matching content hash cannot legitimize a different common fixture definition
        Assert.Contains("governed definition", error.Message, StringComparison.Ordinal);
    }

    private static DeclaredSelftestRoster Authenticate(byte[] bytes)
    {
        return DeclaredSelftestRoster.Authenticate(bytes, Routes(), _ => SelftestInventoryTestData.Payload);
    }

    /// <summary>Numerical route rows cannot substitute a content digest for operative tolerance evidence.</summary>
    /// <param name="kind">One registered per-route numerical purpose.</param>
    [Theory]
    [InlineData("graph_case1a_forward_backward", Label = "graph-digest-only")]
    [InlineData("optimizer_apply_kat", Label = "optimizer-digest-only")]
    public void ShouldRejectDigestOnlyVerdictWhenNumericalRouteRowRequiresTolerance(string kind)
    {
        // Given: A valid complete synthetic roster whose selected numerical row is replaced by an exact digest.
        JsonArray rows = CreateRows();
        JsonObject selected = rows.First(row => row!["purpose"]!.GetValue<string>() == kind)!.AsObject();
        selected["comparison"] = new JsonObject
        {
            ["kind"] = "exact_bytes",
            ["expected_sha256"] = SelftestInventoryTestData.Digest,
        };
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(rows.ToJsonString()));

        // When: Full build-owned roster admission reaches that per-route comparison.
        JsonException error = Assert.Throws<JsonException>(() => Authenticate(bytes));

        // Then: No digest-only numerical verdict is admitted, and the unmodified complete roster remains valid.
        Assert.Contains("contradicts", error.Message, StringComparison.Ordinal);
        Assert.Equal(
            8,
            Authenticate(ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(CreateRows().ToJsonString())))
                .Rows.GetArrayLength()
        );
    }

    private static ExecutionConfiguration Route()
    {
        return ProtocolJson
            .DeserializeRequest(Encoding.UTF8.GetBytes(CapabilityQueryTestContext.RequestJson))
            .RequestedExecution;
    }

    private static ExecutionConfiguration[] Routes()
    {
        ExecutionConfiguration fp32 = Route();
        return
        [
            fp32,
            fp32 with
            {
                ConfigurationId = "dotnet_educational_cpu_scalar_bf16",
                ComputeDtype = "bf16",
                StorageDtype = "bf16",
            },
        ];
    }

    private static JsonArray CreateRows()
    {
        return JsonNode.Parse(CreateAuthenticatedControl().Rows.GetRawText())!.AsArray();
    }
}
