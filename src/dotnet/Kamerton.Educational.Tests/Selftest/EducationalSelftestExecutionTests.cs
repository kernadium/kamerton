using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>
/// Internal execution over explicit authenticated reference records; no public route or private producer admission.
/// </summary>
public sealed class EducationalSelftestExecutionTests
{
    /// <summary>Visits every declared row with native execution and preserves every missing-evidence result.</summary>
    [Fact]
    public void ShouldExecuteEveryDeclaredRowWhenAuthenticatedReferenceInputsAreSupplied()
    {
        // Given: the exact retained reference inventory, both dotnet_educational numeric routes and no reviewed
        // engine envelope.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        Dictionary<string, int> calls = [with(StringComparer.Ordinal)];
        byte[] Read(string digest)
        {
            calls[digest] = calls.GetValueOrDefault(digest) + 1;
            return EducationalSelftestExecutionTestData.Read(digest);
        }

        // When: the private coordinator traverses the complete authenticated declaration in fixture order.
        SelftestExecutionResult aggregate = EducationalSelftestExecution.Engine.Execute(
            roster,
            Read,
            _ => new([]),
            EducationalSelftestExecutionTestData.Catalog()
        );
        ComparisonSequence<SelftestExecutionRowResult> results = aggregate.Rows;

        // Then: all common answers agree and every graph phase/optimizer apply is retained as honest NoEvidence.
        Assert.Equal(
            roster.Rows.EnumerateArray().Select(row => row.GetProperty("fixture_id").GetString()),
            results.Select(row => row.FixtureId)
        );
        Assert.Equal(8, results.Count);
        Assert.Equal(4, results.Count(row => row.ExactBytesMatch == true));
        Assert.Equal(20, results.Sum(row => row.NumericalComparisons.Count));
        Assert.False(aggregate.Passed);
        Assert.All(
            results.Where(row => row.ExactBytesMatch is null).SelectMany(row => row.NumericalComparisons),
            result =>
            {
                ComparisonNoEvidence missing = Assert.IsType<ComparisonNoEvidence>(result);
                Assert.Equal("unresolved_elementary_function_envelope", missing.ReasonId);
            }
        );
        Assert.All(calls.Values, count => Assert.Equal(1, count));
    }

    /// <summary>
    /// A detached provider cannot substitute actual input bytes after reference declaration authentication.
    /// </summary>
    [Fact]
    public void ShouldRejectSubstitutedInputWhenReferenceProviderChangesAfterAuthentication()
    {
        // Given: an authenticated complete declaration followed by a corrupted first common input.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        string selected = roster.Rows[0].GetProperty("input_sha256").GetString()!;
        byte[] Read(string digest)
        {
            byte[] bytes = EducationalSelftestExecutionTestData.Read(digest);
            if (digest == selected)
            {
                bytes[0] ^= 1;
            }
            return bytes;
        }

        // When: the coordinator fetches the actual execution input rather than trusting previous authentication.
        void Execute()
        {
            _ = EducationalSelftestExecution.Engine.Execute(
                roster,
                Read,
                _ => new([]),
                EducationalSelftestExecutionTestData.Catalog()
            );
        }

        // Then: the exact retained identity refuses before any partial row collection can be returned.
        Assert.Throws<JsonException>(Execute);
    }

    /// <summary>Exact mismatch is a retained failure, never an empty or rescued aggregate.</summary>
    [Fact]
    public void ShouldRetainExactMismatchWhenDeclaredCommonAnswerDiffers()
    {
        // Given: the real permutation input with the separately authenticated normal answer substituted.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        JsonElement permutation = roster
            .Rows.EnumerateArray()
            .Single(row => row.GetProperty("fixture_id").GetString() == "random_permutation_kat");
        JsonElement normal = roster
            .Rows.EnumerateArray()
            .Single(row => row.GetProperty("fixture_id").GetString() == "normal_random_numbers_kat");
        JsonObject changed = JsonNode.Parse(permutation.GetRawText())!.AsObject();
        changed["comparison"]!["expected_sha256"] = normal
            .GetProperty("comparison")
            .GetProperty("expected_sha256")
            .GetString();
        using JsonDocument document = JsonDocument.Parse(changed.ToJsonString());

        // When: the actual native permutation executes and exact comparison receives those declared bytes.
        SelftestExecutionRowResult result = EducationalSelftestExecution.Engine.ExecuteCommonRow(
            new DeclaredSelftestRow(
                "random_permutation_kat",
                "random_permutation_kat",
                permutation.GetProperty("input_sha256").GetString()!,
                document.RootElement.GetProperty("comparison")
            ),
            EducationalExecution.Float32Route,
            EducationalSelftestExecutionTestData.Read
        );

        // Then: the mismatch stays false without borrowing a numerical tolerance or overwriting actual words.
        Assert.False(result.ExactBytesMatch);
    }
}
