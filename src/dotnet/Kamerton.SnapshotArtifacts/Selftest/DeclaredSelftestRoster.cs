using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>
/// Authenticates a build-owned declaration and retained fixture bytes without executing or passing selftest.
/// </summary>
internal sealed class DeclaredSelftestRoster
{
    private static readonly string[] CommonIds =
    [
        "dtype_scalar_conversion_kat",
        "initialization_kat",
        "normal_random_numbers_kat",
        "random_permutation_kat",
    ];

    private DeclaredSelftestRoster(byte[] bytes, IReadOnlyList<ExecutionConfiguration> routes)
    {
        Sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes));
        using JsonDocument document = JsonDocument.Parse(bytes);
        Rows = document.RootElement.Clone();
        Fixtures = Array.AsReadOnly(
            Rows.EnumerateArray()
                .Select(row => new DeclaredSelftestRow(
                    SelftestComparisonRecords.Text(row.GetProperty("fixture_id")),
                    SelftestComparisonRecords.Text(row.GetProperty("purpose")),
                    SelftestComparisonRecords.Text(row.GetProperty("input_sha256")),
                    row.GetProperty("comparison").Clone()
                ))
                .ToArray()
        );
        AdmittedRoutes = Array.AsReadOnly(
            routes.OrderBy(SelftestComparisonRecords.RouteSha256, StringComparer.Ordinal).ToArray()
        );
    }

    internal string Sha256 { get; }
    internal JsonElement Rows { get; }
    internal IReadOnlyList<DeclaredSelftestRow> Fixtures { get; }
    internal IReadOnlyList<ExecutionConfiguration> AdmittedRoutes { get; }

    internal static DeclaredSelftestRoster ReadEmbedded(Assembly owner, IReadOnlyList<ExecutionConfiguration> routes)
    {
        return ReadEmbeddedInventory(owner).Expand(routes);
    }

    internal static SelftestFixtureInventory ReadEmbeddedInventory(
        Assembly owner,
        Func<string, byte[]>? readResource = null
    )
    {
        return EmbeddedSelftestResources.ReadInventory(owner, readResource);
    }

    internal static byte[] ReadResource(Assembly owner, string name)
    {
        return EmbeddedSelftestResources.ReadResource(owner, name);
    }

    internal static DeclaredSelftestRoster Authenticate(
        byte[] bytes,
        IReadOnlyList<ExecutionConfiguration> routes,
        Func<string, byte[]> readFixture,
        Dictionary<string, byte[]>? authenticated = null,
        Dictionary<string, string>? assetPolicies = null
    )
    {
        AuthenticateRecords(bytes, ExpectedRows(routes), readFixture, authenticated, assetPolicies);
        return new DeclaredSelftestRoster(bytes, routes);
    }

    /// <summary>Checks the shared inventory's common-row projection without admitting a full engine roster.</summary>
    internal static void ValidateCommonRows(
        byte[] bytes,
        Func<string, byte[]> readFixture,
        Dictionary<string, byte[]>? authenticated = null
    )
    {
        AuthenticateRecords(
            bytes,
            CommonIds.ToDictionary(id => id, _ => (ExecutionConfiguration?)null),
            readFixture,
            authenticated
        );
    }

    private static void AuthenticateRecords(
        byte[] bytes,
        Dictionary<string, ExecutionConfiguration?> expected,
        Func<string, byte[]> readFixture,
        Dictionary<string, byte[]>? authenticated = null,
        Dictionary<string, string>? assetPolicies = null
    )
    {
        try
        {
            AuthenticateDeclaration(
                bytes,
                expected,
                readFixture,
                authenticated ?? [with(StringComparer.Ordinal)],
                assetPolicies ?? [with(StringComparer.Ordinal)]
            );
        }
        catch (ArgumentException error)
        {
            throw new JsonException(
                "Retained selftest declaration contradicts its build-owned fixture inventory.",
                error
            );
        }
    }

    private static void AuthenticateDeclaration(
        byte[] bytes,
        Dictionary<string, ExecutionConfiguration?> expected,
        Func<string, byte[]> readFixture,
        Dictionary<string, byte[]> authenticated,
        Dictionary<string, string> assetPolicies
    )
    {
        if (!bytes.AsSpan().SequenceEqual(ProtocolJson.Canonicalize(bytes)))
        {
            throw new JsonException("Declared selftest roster must be exact canonical array bytes without newline.");
        }
        using JsonDocument document = JsonDocument.Parse(bytes);
        JsonElement rows = document.RootElement;
        SnapshotJson.RequireArray(rows);
        string[] names = [.. rows.EnumerateArray().Select(RequireFixtureId)];
        if (!names.SequenceEqual(expected.Keys.Order(StringComparer.Ordinal)))
        {
            throw new ArgumentException(
                "Declared selftest roster must contain every common and admitted-route row exactly once in order."
            );
        }
        foreach (JsonElement row in rows.EnumerateArray())
        {
            SnapshotJson.RequireFields(row, "fixture_id", "purpose", "contract_id", "input_sha256", "comparison");
            if (
                row.GetProperty("purpose").ValueKind != JsonValueKind.String
                || string.IsNullOrWhiteSpace(row.GetProperty("purpose").GetString())
                || row.GetProperty("contract_id").ValueKind != JsonValueKind.String
                || !ArtifactIdentitySyntax.IsContractId(row.GetProperty("contract_id").GetString())
            )
            {
                throw new JsonException("Selftest declaration purpose or contract spelling is malformed.");
            }
            ExecutionConfiguration? route = expected[row.GetProperty("fixture_id").GetString()!];
            if (route is null)
            {
                RequireCommonIdentity(row);
            }
            else
            {
                string name = row.GetProperty("fixture_id").GetString()!.Split("__", StringSplitOptions.None)[0];
                SelftestComparisonRecords.RequireText(row.GetProperty("purpose"), name);
                SelftestComparisonRecords.RequireText(row.GetProperty("contract_id"), ProtocolConstants.ContractId);
            }
            AuthenticateFixture(row.GetProperty("input_sha256"), readFixture, authenticated);
            RequireComparison(row.GetProperty("comparison"), route, readFixture, authenticated, assetPolicies);
        }
    }

    private static void RequireCommonIdentity(JsonElement row)
    {
        string name = row.GetProperty("fixture_id").GetString()!;
        string contract = name switch
        {
            "dtype_scalar_conversion_kat" => "kamerton:scalar_conversion_kat:1.0",
            "initialization_kat" => "kamerton:initialization:1.0",
            "normal_random_numbers_kat" or "random_permutation_kat" => ProtocolConstants.ContractId,
            _ => throw new JsonException("Selftest common fixture identity is unsupported."),
        };
        if (row.GetProperty("purpose").GetString() != name || row.GetProperty("contract_id").GetString() != contract)
        {
            throw new JsonException(
                "Selftest common fixture purpose or contract differs from its governed definition."
            );
        }
    }

    private static string RequireFixtureId(JsonElement row)
    {
        SnapshotJson.RequireFields(row, "fixture_id", "purpose", "contract_id", "input_sha256", "comparison");
        JsonElement identity = row.GetProperty("fixture_id");
        return identity.ValueKind == JsonValueKind.String
            ? identity.GetString()!
            : throw new JsonException("Selftest fixture ID must be a string.");
    }

    private static Dictionary<string, ExecutionConfiguration?> ExpectedRows(
        IReadOnlyList<ExecutionConfiguration> routes
    )
    {
        if (routes.Count == 0)
        {
            throw new ArgumentException(
                "Declared selftest roster requires the build's complete admitted execution routes."
            );
        }
        Dictionary<string, ExecutionConfiguration?> expected = CommonIds.ToDictionary(
            id => id,
            _ => (ExecutionConfiguration?)null
        );
        foreach (ExecutionConfiguration route in routes)
        {
            string digest = SelftestComparisonRecords.RouteSha256(route);
            expected.Add("graph_case1a_forward_backward__" + digest, route);
            expected.Add("optimizer_apply_kat__" + digest, route);
        }
        return expected;
    }

    private static void RequireComparison(
        JsonElement comparison,
        ExecutionConfiguration? route,
        Func<string, byte[]> readFixture,
        Dictionary<string, byte[]> authenticated,
        Dictionary<string, string> assetPolicies
    )
    {
        if (
            comparison.ValueKind != JsonValueKind.Object
            || !comparison.TryGetProperty("kind", out JsonElement kindElement)
            || kindElement.ValueKind != JsonValueKind.String
        )
        {
            throw new JsonException("Selftest comparison kind must be a string.");
        }
        string? kind = kindElement.GetString();
        if (kind == "exact_bytes")
        {
            if (route is not null)
            {
                throw new ArgumentException(
                    "Per-admitted-route graph and optimizer rows require numerical evidence, never a digest-only verdict."
                );
            }
            SnapshotJson.RequireFields(comparison, "kind", "expected_sha256");
            AuthenticateFixture(comparison.GetProperty("expected_sha256"), readFixture, authenticated);
            return;
        }
        if (kind != "numerical" || route is null)
        {
            throw new ArgumentException("Selftest declaration has an incompatible comparison kind.");
        }
        RequireNumericalComparison(comparison, route, readFixture, authenticated, assetPolicies);
    }

    private static void RequireNumericalComparison(
        JsonElement comparison,
        ExecutionConfiguration route,
        Func<string, byte[]> readFixture,
        Dictionary<string, byte[]> authenticated,
        Dictionary<string, string> assetPolicies
    )
    {
        bool graph = comparison.TryGetProperty("comparisons", out _);
        SnapshotJson.RequireFields(comparison, "kind", graph ? "comparisons" : "variants", "admitted_route");
        SnapshotJson.RequireEqual(
            comparison.GetProperty("admitted_route"),
            JsonSerializer.SerializeToElement(route),
            "selftest admitted route"
        );
        JsonObject template = JsonNode.Parse(comparison.GetRawText())!.AsObject();
        template.Remove("admitted_route");
        SelftestComparisonRecords.Validate(
            JsonSerializer.SerializeToElement(template),
            graph,
            readFixture,
            authenticated,
            assetPolicies
        );
    }

    private static byte[] AuthenticateFixture(
        JsonElement identity,
        Func<string, byte[]> readFixture,
        Dictionary<string, byte[]> authenticated
    )
    {
        SnapshotJson.RequireDigest(identity);
        string digest = identity.GetString()!;
        return SelftestComparisonRecords.ReadAuthenticated(digest, readFixture, authenticated);
    }
}

/// <summary>Validated immutable execution-row metadata, decoded once by roster admission.</summary>
internal sealed record DeclaredSelftestRow(string FixtureId, string Purpose, string InputSha256, JsonElement Comparison)
{
    internal bool IsExact => Comparison.GetProperty("kind").GetString() == "exact_bytes";
    internal string ExpectedSha256 =>
        IsExact
            ? SelftestComparisonRecords.Text(Comparison.GetProperty("expected_sha256"))
            : throw new InvalidOperationException(
                "Numerical rows have compared pack identities rather than one exact answer."
            );
}
