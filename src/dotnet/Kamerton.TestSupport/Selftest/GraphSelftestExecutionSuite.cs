using System;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;

namespace Kamerton.TestSupport.Selftest;

/// <summary>Shared source-focused graph selftest execution checks run against each engine.</summary>
public abstract class GraphSelftestExecutionSuite
{
    /// <summary>Runs the retained graph with all comparison outputs, not a shortcut that reads its answers.</summary>
    /// <param name="bfloat16">Whether the selected ordinary route uses bf16 compute storage.</param>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldEmitCompleteGraphObservationsWhenSelectedRetainedCaseExecutes(bool bfloat16)
    {
        // Given: the retained SCEN-001 case1a source manifest and an explicit admitted numeric route
        RetainedSelftestCase fixture = ReadCase(bfloat16);
        ExecutionConfiguration route = SelectRoute(bfloat16);

        // When: ordinary graph forward and matching backward actually execute
        (SnapshotArtifactSource forward, SnapshotArtifactSource backward) = Execute(fixture, route);
        using (forward)
        using (backward)
        {
            // Then: every retained graph comparison tensor is present with authenticated physical bytes
            Assert.Equal(3, forward.Inventory.GetArrayLength());
            Assert.Equal(14, backward.Inventory.GetArrayLength());
            Assert.Equal(
                ["blocks.00000000.next_residual_stream", "blocks.00000001.next_residual_stream", "prediction"],
                forward.Inventory.EnumerateArray().Select(record => record.GetProperty("name").GetString())
            );
            Assert.All(forward.Inventory.EnumerateArray(), record =>
                Assert.Equal(bfloat16 ? 4 : 1, record.GetProperty("dtype_code").GetInt32())
            );
            Assert.All(backward.Inventory.EnumerateArray(), record =>
                Assert.Equal(
                    bfloat16 && record.GetProperty("name").GetString() == "input_gradient" ? 4 : 1,
                    record.GetProperty("dtype_code").GetInt32()
                )
            );
            Assert.Contains(backward.Inventory.EnumerateArray(), record =>
                record.GetProperty("name").GetString() == "loss"
                && record.GetProperty("shape_dimensions").GetArrayLength() == 0
            );
            Assert.NotEqual(new string('0', 64), forward.Sha256);
            Assert.NotEqual(new string('0', 64), backward.Sha256);
        }
    }

    /// <summary>Refuses a mismatched selected dtype before graph execution instead of substituting a profile.</summary>
    [Fact]
    public void ShouldRejectRetainedNumericModeMismatchWhenSelectedRouteDiffers()
    {
        // Given: a retained bf16 source manifest and the exact fp32 executable route
        RetainedSelftestCase fixture = ReadCase(true);
        bool numericalStarted = false;

        // When: the caller tries to execute the fixture under a different numeric mode
        void ExecuteMismatch()
        {
            _ = Execute(fixture, SelectRoute(bfloat16: false), () => numericalStarted = true);
        }

        // Then: source admission rejects the contradiction without a fallback route
        Assert.Throws<JsonException>(ExecuteMismatch);
        Assert.False(numericalStarted);
    }

    /// <summary>
    /// Joins actual graph payloads to all retained comparison roles without borrowing the canonical route for the
    /// engine.
    /// </summary>
    /// <param name="bfloat16">Whether the selected ordinary route uses bf16 compute storage.</param>
    /// <param name="isForward">The independently addressed comparison phase.</param>
    [Theory]
    [InlineData(false, true, Label = "fp32-forward")]
    [InlineData(false, false, Label = "fp32-backward")]
    [InlineData(true, true, Label = "bf16-forward")]
    [InlineData(true, false, Label = "bf16-backward")]
    public void ShouldReturnNoEvidenceWhenActualGraphHasNoReviewedElementaryRouteBindings(bool bfloat16, bool isForward)
    {
        // Given: complete retained case1a outputs and the exact existing one-route catalog
        RetainedSelftestCase fixture = ReadCase(bfloat16);
        ElementaryEnvelopeCatalog catalog = RetainedEnvelopeCatalog.Read(
            SelftestFixtureInventory.Current.ReadEnvelopeCatalog()
        );
        ExecutionConfiguration route = SelectRoute(bfloat16);

        // When: real forward/backward execute and their complete payloads bind to the retained TOL-001 rows
        (SnapshotArtifactSource forward, SnapshotArtifactSource backward) = Execute(fixture, route);
        using (forward)
        using (backward)
        {
            SnapshotArtifactSource observed = isForward ? forward : backward;
            ToleranceComparisonResult result = RetainedGraphComparison.Compare(
                fixture,
                observed,
                isForward,
                new ComparisonSequence<ElementaryRouteBinding>([]),
                catalog
            );

            // Then: missing engine-specific reviewed bindings remain exact no_evidence, never a numerical PASS
            ComparisonNoEvidence refused = Assert.IsType<ComparisonNoEvidence>(result);
            Assert.Equal("no_evidence", refused.Status);
            Assert.Equal("unresolved_elementary_function_envelope", refused.ReasonId);
            Assert.NotEmpty(refused.DetailIds);
            Assert.Equal(refused.DetailIds.Order(ComparisonIdentifierOrder.Bytewise), refused.DetailIds);
            Assert.Equal(isForward ? 3 : 14, RetainedGraphComparison.Sites(fixture, isForward).Count);
        }
    }

    /// <summary>Returns the engine's admitted fp32 or bf16 route.</summary>
    internal abstract ExecutionConfiguration SelectRoute(bool bfloat16);

    /// <summary>Runs the engine's graph selftest execution against the authenticated case.</summary>
    internal abstract (SnapshotArtifactSource Forward, SnapshotArtifactSource Backward) Execute(
        RetainedSelftestCase fixture,
        ExecutionConfiguration route,
        Action? numericalStarted = null
    );

    private static RetainedSelftestCase ReadCase(bool bfloat16)
    {
        (string digest, byte[] bytes) = GraphSelftestFixture.ReadCase1a(bfloat16);
        return RetainedSelftestCase.Authenticate(bytes, (ulong)bytes.LongLength, digest, Read);
    }

    private static byte[] Read(string digest)
    {
        return DeclaredSelftestRoster.ReadResource(
            typeof(DeclaredSelftestRoster).Assembly,
            "Kamerton.SnapshotArtifacts.Selftest." + digest
        );
    }
}
