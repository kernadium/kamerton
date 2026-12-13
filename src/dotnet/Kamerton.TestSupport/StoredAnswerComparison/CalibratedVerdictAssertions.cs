using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using Xunit;
using Xunit.Sdk;

namespace Kamerton.TestSupport.StoredAnswerComparison;

/// <summary>Shared inventory, two-way phase-table, and verdict assertions for canonical stored-answer tests.</summary>
internal static class CalibratedVerdictAssertions
{
    private static readonly string[] ExpectedScenarios = ["1a", "1b", "1-adv", "2a", "2b", "3"];

    internal static (string RosterId, string PhaseId)[] ReadGraphContexts(Type suiteType, string methodName)
    {
        MethodInfo method = suiteType.GetMethod(methodName)
            ?? throw new InvalidOperationException($"Missing graph comparison method '{methodName}'.");
        return
        [
            .. method
                .GetCustomAttributes<InlineDataAttribute>(inherit: false)
                .Select(attribute => ((string)attribute.Data[0]!, (string)attribute.Data[1]!)),
        ];
    }

    internal static (string RosterId, uint ApplyIndex)[] ReadOptimizerContexts(Type suiteType, string methodName)
    {
        MethodInfo method = suiteType.GetMethod(methodName)
            ?? throw new InvalidOperationException($"Missing optimizer comparison method '{methodName}'.");
        return
        [
            .. method
                .GetCustomAttributes<InlineDataAttribute>(inherit: false)
                .Select(attribute => ((string)attribute.Data[0]!, (uint)attribute.Data[1]!)),
        ];
    }

    internal static Dictionary<string, CalibratedInventoryEntry> GraphPhaseInventory(
        CanonicalStoredAnswerTransport transport,
        string rosterId,
        string phaseId
    )
    {
        return transport
            .CalibratedInventory.Where(entry =>
                entry.RosterId == rosterId && entry.PhaseId == phaseId && entry.Family == "graph"
            )
            .ToDictionary(entry => entry.Role, StringComparer.Ordinal);
    }

    internal static Dictionary<string, CalibratedInventoryEntry> OptimizerPhaseInventory(
        CanonicalStoredAnswerTransport transport,
        string rosterId,
        string phaseId
    )
    {
        return transport
            .CalibratedInventory.Where(entry =>
                entry.RosterId == rosterId && entry.PhaseId == phaseId && entry.Family != "graph"
            )
            .ToDictionary(entry => entry.ComparisonId, StringComparer.Ordinal);
    }

    internal static void AssertTwoWayPhaseEquality(
        IReadOnlyList<CalibratedInventoryEntry> storeRows,
        IReadOnlyList<(string RosterId, string PhaseId)> graphContexts,
        IReadOnlyList<(string RosterId, uint ApplyIndex)> optimizerContexts
    )
    {
        string[] declaredGraphPhases =
        [
            .. graphContexts.Select(context => context.RosterId + "/" + context.PhaseId).Order(StringComparer.Ordinal),
        ];
        string[] storedGraphPhases =
        [
            .. storeRows
                .Where(entry => entry.Family == "graph")
                .Select(entry => entry.RosterId + "/" + entry.PhaseId)
                .Distinct(StringComparer.Ordinal)
                .Order(StringComparer.Ordinal),
        ];
        Assert.Equal(storedGraphPhases, declaredGraphPhases);

        string[] declaredOptimizerPhases =
        [
            .. optimizerContexts
                .Select(context =>
                    context.RosterId + "/apply" + context.ApplyIndex.ToString("D2", CultureInfo.InvariantCulture)
                )
                .Order(StringComparer.Ordinal),
        ];
        string[] storedOptimizerPhases =
        [
            .. storeRows
                .Where(entry => entry.Family != "graph")
                .Select(entry => entry.RosterId + "/" + entry.PhaseId)
                .Distinct(StringComparer.Ordinal)
                .Order(StringComparer.Ordinal),
        ];
        Assert.Equal(storedOptimizerPhases, declaredOptimizerPhases);
    }

    internal static void AssertPlantedGraphRejection(
        CanonicalStoredAnswerTransport transport,
        string defectKind,
        CanonicalGraphPhaseVerdict? verdict,
        InvalidOperationException? refusal
    )
    {
        if (defectKind is "missing_role" or "wrong_shape")
        {
            Assert.NotNull(refusal);
            string expectedFragment =
                defectKind == "missing_role"
                    ? "mandatory persisted role closure differs"
                    : "exact dtype or shape differs";
            Assert.Contains(expectedFragment, refusal.Message, StringComparison.Ordinal);
            return;
        }

        Assert.Null(refusal);
        Assert.NotNull(verdict);
        CanonicalRoleVerdict logitsRole = Assert.Single(verdict.ForwardRoles, role => role.RoleIdentifier == "logits");
        Assert.False(logitsRole.Passed);
        string expectedReason = defectKind == "nonfinite_bf16_infinity" ? "nonfinite_candidate" : "normwise_limit";
        Assert.Contains(expectedReason, logitsRole.FailureReasonIds);
        Dictionary<string, CalibratedInventoryEntry> expectedByRole = GraphPhaseInventory(transport, "1b", "phase01");
        Assert.ThrowsAny<XunitException>(() =>
            AssertRoleVerdictsAgainstInventory(
                "1b",
                "phase01",
                [.. verdict.ForwardRoles, .. verdict.BackwardRoles],
                expectedByRole
            )
        );
    }

    internal static void AssertPlantedOptimizerRejection(
        CanonicalStoredAnswerTransport transport,
        string defectKind,
        string expectedReason,
        CanonicalOptimizerPhaseVerdict? verdict,
        InvalidOperationException? refusal
    )
    {
        if (defectKind == "nonfinite_master")
        {
            Assert.NotNull(refusal);
            Assert.Contains(expectedReason, refusal.Message, StringComparison.OrdinalIgnoreCase);
            return;
        }

        Assert.Null(refusal);
        Assert.NotNull(verdict);
        Dictionary<string, CalibratedInventoryEntry> expectedByComparisonId = OptimizerPhaseInventory(
            transport,
            "1-adv",
            "apply01"
        );
        AssertOptimizerWholeAssetStatus(verdict, expectedByComparisonId, expectPassing: false);
        if (defectKind == "wrong_update_count")
        {
            Assert.Contains(expectedReason, verdict.ExactFailureReasonIds);
            return;
        }

        Assert.Contains(verdict.Roles, role =>
            !role.Passed && role.FailureReasonIds.Contains(expectedReason, StringComparer.Ordinal)
        );
        Assert.ThrowsAny<XunitException>(() =>
            AssertRoleVerdictsAgainstInventory("1-adv", "apply01", verdict.Roles, expectedByComparisonId)
        );
    }

    internal static void AssertOptimizerWholeAssetStatus(
        CanonicalOptimizerPhaseVerdict verdict,
        Dictionary<string, CalibratedInventoryEntry> expectedByComparisonId,
        bool expectPassing
    )
    {
        bool allRolesControlled = expectedByComparisonId.Values.All(entry => entry.ControlScreenMet);
        string expectedStatus =
            !allRolesControlled ? "no_evidence"
            : expectPassing ? "pass"
            : "fail";
        Assert.Equal(expectedStatus, verdict.WholeAssetStatus);
        if (expectPassing)
        {
            Assert.Empty(verdict.ExactFailureReasonIds);
        }
    }

    internal static void AssertRoleVerdictsAgainstInventory(
        string rosterId,
        string phaseId,
        IReadOnlyList<CanonicalRoleVerdict> observedRoles,
        Dictionary<string, CalibratedInventoryEntry> expectedByIdentifier
    )
    {
        foreach (CanonicalRoleVerdict role in observedRoles)
        {
            CalibratedInventoryEntry expected = expectedByIdentifier[role.RoleIdentifier];
            if (expected.ControlScreenMet)
            {
                Assert.False(role.IsNoEvidence, $"{rosterId}/{phaseId}/{role.RoleIdentifier}: {role.RawJson}");
                Assert.True(role.Passed, $"{rosterId}/{phaseId}/{role.RoleIdentifier}: {role.RawJson}");
            }
            else
            {
                Assert.True(role.IsNoEvidence, $"{rosterId}/{phaseId}/{role.RoleIdentifier}: {role.RawJson}");
                Assert.Equal("calibrated_required_control_evidence", role.NoEvidenceReasonId);
            }
        }
    }

    internal static void RecordJudgedRole(
        string rosterId,
        string key,
        CanonicalRoleVerdict role,
        HashSet<string> judgedKeys,
        Dictionary<string, ScenarioCountAccumulator> countsByScenario
    )
    {
        if (!countsByScenario.TryGetValue(rosterId, out ScenarioCountAccumulator? accumulator))
        {
            accumulator = new ScenarioCountAccumulator();
            countsByScenario.Add(rosterId, accumulator);
        }

        Assert.True(judgedKeys.Add(key));
        if (role.IsNoEvidence && role.NoEvidenceReasonId == "calibrated_required_control_evidence")
        {
            accumulator.NoEvidence++;
        }
        else if (role.Passed)
        {
            accumulator.Checked++;
        }
        else
        {
            accumulator.Failed++;
        }
    }

    internal static void AssertScenarioCounts(
        IReadOnlyList<CalibratedInventoryEntry> storeRows,
        Dictionary<string, ScenarioCountAccumulator> actualCounts
    )
    {
        Dictionary<string, ScenarioCountExpectation> expectedByScenario = BuildExpectedCounts(storeRows);
        Assert.Equal(
            ExpectedScenarios.Order(StringComparer.Ordinal),
            expectedByScenario.Keys.Order(StringComparer.Ordinal)
        );
        Assert.Equal(
            expectedByScenario.Keys.Order(StringComparer.Ordinal),
            actualCounts.Keys.Order(StringComparer.Ordinal)
        );

        int totalChecked = 0;
        int totalNoEvidence = 0;
        foreach ((string rosterId, ScenarioCountExpectation expected) in expectedByScenario)
        {
            ScenarioCountAccumulator observed = actualCounts[rosterId];
            Assert.Equal(0, observed.Failed);
            Assert.Equal(expected.Checked, observed.Checked);
            Assert.Equal(expected.NoEvidence, observed.NoEvidence);
            totalChecked += observed.Checked;
            totalNoEvidence += observed.NoEvidence;
        }

        Assert.Equal(storeRows.Count, totalChecked + totalNoEvidence);
    }

    private static Dictionary<string, ScenarioCountExpectation> BuildExpectedCounts(
        IReadOnlyList<CalibratedInventoryEntry> storeRows
    )
    {
        Dictionary<string, ScenarioCountAccumulator> expected = [with(StringComparer.Ordinal)];
        foreach (CalibratedInventoryEntry entry in storeRows)
        {
            if (!expected.TryGetValue(entry.RosterId, out ScenarioCountAccumulator? accumulator))
            {
                accumulator = new ScenarioCountAccumulator();
                expected.Add(entry.RosterId, accumulator);
            }

            if (entry.ControlScreenMet)
            {
                accumulator.Checked++;
            }
            else
            {
                accumulator.NoEvidence++;
            }
        }

        return expected.ToDictionary(
            pair => pair.Key,
            pair => new ScenarioCountExpectation(pair.Value.Checked, pair.Value.NoEvidence),
            StringComparer.Ordinal
        );
    }
}

internal sealed record ScenarioCountExpectation(int Checked, int NoEvidence);

internal sealed class ScenarioCountAccumulator
{
    internal int Checked { get; set; }
    internal int NoEvidence { get; set; }
    internal int Failed { get; set; }
}
