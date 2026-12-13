using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;
using static Kamerton.Optimized.Tests.Selftest.OptimizedSelftestExecutionTestData;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;

namespace Kamerton.Optimized.Tests.Selftest;

/// <summary>
/// Complete internal dotnet_optimized traversal, with an explicit reference source and no public producer admission.
/// </summary>
public sealed class OptimizedSelftestExecutionTests
{
    /// <summary>
    /// Retains every actual graph/apply comparison rather than rescuing unresolved numerical evidence.
    /// </summary>
    [Fact]
    public void ShouldExecuteEveryDeclaredRowWhenAuthenticatedReferenceInputsAreSupplied()
    {
        // Given: both dotnet_optimized routes, the authenticated retained inventory and no reviewed elementary
        // bindings.
        DeclaredSelftestRoster roster = Roster();
        Dictionary<string, int> calls = [with(StringComparer.Ordinal)];
        byte[] ReadOnce(string digest)
        {
            calls[digest] = calls.GetValueOrDefault(digest) + 1;
            return Read(digest);
        }

        // When: dotnet_optimized selects and executes its ordinary SIMD graph and optimizer implementations.
        SelftestExecutionResult aggregate = OptimizedSelftestExecution.Engine.Execute(
            roster,
            ReadOnce,
            _ => new([]),
            Catalog()
        );

        // Then: complete ordered traversal preserves all four exact answers and twenty honest NoEvidence results.
        Assert.Equal(
            roster.Rows.EnumerateArray().Select(row => row.GetProperty("fixture_id").GetString()),
            aggregate.Rows.Select(row => row.FixtureId)
        );
        Assert.Equal(8, aggregate.Rows.Count);
        Assert.Equal(4, aggregate.Rows.Count(row => row.ExactBytesMatch == true));
        Assert.Equal(20, aggregate.Rows.Sum(row => row.NumericalComparisons.Count));
        Assert.False(aggregate.Passed);
        Assert.All(
            aggregate.Rows.Where(row => row.ExactBytesMatch is null).SelectMany(row => row.NumericalComparisons),
            result =>
                Assert.Equal(
                    "unresolved_elementary_function_envelope",
                    Assert.IsType<ComparisonNoEvidence>(result).ReasonId
                )
        );
        Assert.All(calls.Values, count => Assert.Equal(1, count));
    }

    /// <summary>Reference route declarations do not grant engine, dtype or provider substitution.</summary>
    /// <param name="mutation">One contradictory route member.</param>
    [Theory]
    [InlineData("engine", Label = "foreign-engine")]
    [InlineData("provider", Label = "foreign-provider")]
    [InlineData("accumulation", Label = "unsupported-accumulation")]
    public void ShouldRejectForeignRouteWhenDeclarationContradictsOptimizedExecution(string mutation)
    {
        // Given: an authenticated declaration of a well-formed route not owned by dotnet_optimized.
        ExecutionConfiguration route = mutation switch
        {
            "engine" => ExecutionConfigurations.Float32Route with { EngineId = "dotnet_educational" },
            "provider" => ExecutionConfigurations.Float32Route with { ProviderId = "unselected_provider" },
            _ => ExecutionConfigurations.Float32Route with { AccumulationDtype = "bf16" },
        };
        DeclaredSelftestRoster roster = Roster([route]);
        byte[] RefuseFetch(string digest)
        {
            throw new InvalidOperationException("Foreign routes must be refused before input work.");
        }

        // When: the engine-owned dispatch boundary admits the complete route before reading a fixture.
        void Execute()
        {
            _ = OptimizedSelftestExecution.Engine.Execute(roster, RefuseFetch, _ => new([]), Catalog());
        }

        // Then: route refusal is explicit, not a fallback, partial traversal or common-row success.
        Assert.Throws<ArgumentException>(Execute);
    }

    /// <summary>Actual common input fetches remain authenticated after the roster was admitted.</summary>
    [Fact]
    public void ShouldRejectSubstitutedInputWhenReferenceProviderChangesAfterAuthentication()
    {
        // Given: a complete declaration followed by corruption of its actual first execution input.
        DeclaredSelftestRoster roster = Roster();
        string selected = roster.Rows[0].GetProperty("input_sha256").GetString()!;
        byte[] Corrupt(string digest)
        {
            byte[] bytes = Read(digest);
            if (digest == selected)
            {
                bytes[0] ^= 1;
            }
            return bytes;
        }

        // When: dotnet_optimized obtains current bytes for actual execution, not only the admitted declaration.
        void Execute()
        {
            _ = OptimizedSelftestExecution.Engine.Execute(roster, Corrupt, _ => new([]), Catalog());
        }

        // Then: identity authentication rejects before any partial result can be returned.
        Assert.Throws<JsonException>(Execute);
    }
}
