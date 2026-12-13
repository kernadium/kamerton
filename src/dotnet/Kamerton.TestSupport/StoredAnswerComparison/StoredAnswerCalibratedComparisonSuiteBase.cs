using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Xunit;

namespace Kamerton.TestSupport.StoredAnswerComparison;

/// <summary>Serialized forward and backward TensorPacks produced by one engine.</summary>
internal sealed record StoredAnswerGraphPackCapture(byte[] ForwardPack, byte[] BackwardPack);

/// <summary>Engine-specific graph and optimizer executor feeding raw candidate packs to the canonical judge.</summary>
internal interface IStoredAnswerScenarioRunner
{
    StoredAnswerGraphPackCapture ExecuteGraphPhase(StoredAnswerCase scenario, string phaseId);

    CanonicalOptimizerMembers ExecuteOptimizerApply(StoredAnswerCase scenario, uint applyIndex);
}

/// <summary>
/// Shared six-scenario BF16 stored-answer comparison suite (1a, 1b, 1-adv, 2a, 2b, 3) routed through the single
/// canonical Python TOL-001 judge (kamerton_canonical), including calibration-driven closure and negative controls.
/// </summary>
public abstract class StoredAnswerCalibratedComparisonSuiteBase
{
    private const string Case1AControlGapRole = "blocks.00000000.down_projection.weight";

    private static readonly ConcurrentDictionary<string, CanonicalGraphPhaseVerdict> GraphVerdictCache = new(
        StringComparer.Ordinal
    );
    private static readonly ConcurrentDictionary<string, CanonicalOptimizerPhaseVerdict> OptimizerVerdictCache = new(
        StringComparer.Ordinal
    );

    private protected abstract IStoredAnswerScenarioRunner CreateRunner();

    /// <summary>Judges every stored forward and backward graph role for one phase via kamerton_canonical.</summary>
    /// <param name="rosterId">Canonical scenario roster identifier.</param>
    /// <param name="phaseId">Phase or apply identifier within the scenario.</param>
    [Theory]
    [InlineData("1a", "phase01", Label = "graph-1a-phase01")]
    [InlineData("1b", "phase01", Label = "graph-1b-phase01")]
    [InlineData("1-adv", "apply01", Label = "graph-1-adv-apply01")]
    [InlineData("2a", "apply01", Label = "graph-2a-apply01")]
    [InlineData("2a", "apply02", Label = "graph-2a-apply02")]
    [InlineData("2a", "apply03", Label = "graph-2a-apply03")]
    [InlineData("2a", "apply04", Label = "graph-2a-apply04")]
    [InlineData("2b", "apply01", Label = "graph-2b-apply01")]
    [InlineData("2b", "apply02", Label = "graph-2b-apply02")]
    [InlineData("2b", "apply03", Label = "graph-2b-apply03")]
    [InlineData("2b", "apply04", Label = "graph-2b-apply04")]
    [InlineData("3", "apply01", Label = "graph-3-apply01")]
    [InlineData("3", "apply02", Label = "graph-3-apply02")]
    [InlineData("3", "apply03", Label = "graph-3-apply03")]
    [InlineData("3", "apply04", Label = "graph-3-apply04")]
    public void ShouldPassCanonicalGraphComparisonWhenScenarioExecutes(string rosterId, string phaseId)
    {
        // Given: authenticated BF16 case and canonical calibrated inventory rows for this phase.
        Dictionary<string, CalibratedInventoryEntry> expectedByRole = CalibratedVerdictAssertions.GraphPhaseInventory(
            CanonicalStoredAnswerTransport.Current,
            rosterId,
            phaseId
        );

        // When: the engine executes forward and backward and the single canonical judge scores every role.
        CanonicalGraphPhaseVerdict verdict = EvaluateGraphContext(rosterId, phaseId);
        List<CanonicalRoleVerdict> observedRoles = [.. verdict.ForwardRoles, .. verdict.BackwardRoles];

        // Then: judged role keys match store rows exactly and every role passes or remains honest no_evidence.
        Assert.Equal(
            expectedByRole.Keys.Order(StringComparer.Ordinal),
            observedRoles.Select(role => role.RoleIdentifier).Order(StringComparer.Ordinal)
        );
        CalibratedVerdictAssertions.AssertRoleVerdictsAgainstInventory(
            rosterId,
            phaseId,
            observedRoles,
            expectedByRole
        );
    }

    /// <summary>
    /// Judges every stored optimizer master, moment and cohort role for one apply via kamerton_canonical.
    /// </summary>
    /// <param name="rosterId">Canonical scenario roster identifier.</param>
    /// <param name="applyIndex">One-based optimizer apply index.</param>
    [Theory]
    [InlineData("1-adv", 1u, Label = "optimizer-1-adv-apply01")]
    [InlineData("2a", 1u, Label = "optimizer-2a-apply01")]
    [InlineData("2a", 2u, Label = "optimizer-2a-apply02")]
    [InlineData("2a", 3u, Label = "optimizer-2a-apply03")]
    [InlineData("2a", 4u, Label = "optimizer-2a-apply04")]
    [InlineData("2b", 1u, Label = "optimizer-2b-apply01")]
    [InlineData("2b", 2u, Label = "optimizer-2b-apply02")]
    [InlineData("2b", 3u, Label = "optimizer-2b-apply03")]
    [InlineData("2b", 4u, Label = "optimizer-2b-apply04")]
    [InlineData("3", 1u, Label = "optimizer-3-apply01")]
    [InlineData("3", 2u, Label = "optimizer-3-apply02")]
    [InlineData("3", 3u, Label = "optimizer-3-apply03")]
    [InlineData("3", 4u, Label = "optimizer-3-apply04")]
    public void ShouldPassCanonicalOptimizerComparisonWhenApplyExecutes(string rosterId, uint applyIndex)
    {
        // Given: authenticated BF16 optimizer apply and canonical calibrated inventory rows for this apply.
        string phaseId = "apply" + applyIndex.ToString("D2", CultureInfo.InvariantCulture);
        Dictionary<string, CalibratedInventoryEntry> expectedByComparisonId =
            CalibratedVerdictAssertions.OptimizerPhaseInventory(
                CanonicalStoredAnswerTransport.Current,
                rosterId,
                phaseId
            );

        // When: the engine executes the optimizer apply and kamerton_canonical judges the four members.
        CanonicalOptimizerPhaseVerdict verdict = EvaluateOptimizerContext(rosterId, applyIndex);

        // Then: whole-asset status, update count, comparison IDs, and every role verdict match the inventory.
        CalibratedVerdictAssertions.AssertOptimizerWholeAssetStatus(
            verdict,
            expectedByComparisonId,
            expectPassing: true
        );
        Assert.Equal(
            expectedByComparisonId.Keys.Order(StringComparer.Ordinal),
            verdict.Roles.Select(role => role.RoleIdentifier).Order(StringComparer.Ordinal)
        );
        CalibratedVerdictAssertions.AssertRoleVerdictsAgainstInventory(
            rosterId,
            phaseId,
            verdict.Roles,
            expectedByComparisonId
        );
    }

    /// <summary>
    /// Asserts two-way phase-table equality and that the judged key set and per-scenario counts across all six BF16
    /// scenarios match the registered calibration rows loaded from kamerton_canonical with zero failures.
    /// </summary>
    [Fact]
    public void ShouldMatchExactPerScenarioCountsWhenCompleteCalibratedInventoryExecutes()
    {
        // Given: complete canonical calibrated inventory and inline theory phase tables.
        CanonicalStoredAnswerTransport transport = CanonicalStoredAnswerTransport.Current;
        IReadOnlyList<CalibratedInventoryEntry> storeRows = transport.CalibratedInventory;
        (string RosterId, string PhaseId)[] graphContexts = CalibratedVerdictAssertions.ReadGraphContexts(
            typeof(StoredAnswerCalibratedComparisonSuiteBase),
            nameof(ShouldPassCanonicalGraphComparisonWhenScenarioExecutes)
        );
        (string RosterId, uint ApplyIndex)[] optimizerContexts = CalibratedVerdictAssertions.ReadOptimizerContexts(
            typeof(StoredAnswerCalibratedComparisonSuiteBase),
            nameof(ShouldPassCanonicalOptimizerComparisonWhenApplyExecutes)
        );
        CalibratedVerdictAssertions.AssertTwoWayPhaseEquality(storeRows, graphContexts, optimizerContexts);
        Dictionary<string, CalibratedInventoryEntry> storeByKey = storeRows.ToDictionary(
            entry => entry.RoleKey,
            StringComparer.Ordinal
        );
        Dictionary<string, ScenarioCountAccumulator> actualCounts = [with(StringComparer.Ordinal)];
        HashSet<string> judgedKeys = [with(StringComparer.Ordinal)];

        // When: every graph and optimizer context across all six scenarios is judged via kamerton_canonical.
        foreach ((string rosterId, string phaseId) in graphContexts)
        {
            StoredAnswerCase scenario = transport.GetCase(rosterId, "bf16");
            CanonicalGraphPhaseVerdict verdict = EvaluateGraphContext(rosterId, phaseId);
            foreach (CanonicalRoleVerdict role in verdict.ForwardRoles.Concat(verdict.BackwardRoles))
            {
                string key = string.Join(
                    '\0',
                    scenario.CaseId,
                    rosterId,
                    "bf16",
                    phaseId,
                    "graph",
                    role.RoleIdentifier
                );
                CalibratedVerdictAssertions.RecordJudgedRole(rosterId, key, role, judgedKeys, actualCounts);
            }
        }

        foreach ((string rosterId, uint applyIndex) in optimizerContexts)
        {
            string phaseId = "apply" + applyIndex.ToString("D2", CultureInfo.InvariantCulture);
            Dictionary<string, CalibratedInventoryEntry> phaseRows =
                CalibratedVerdictAssertions.OptimizerPhaseInventory(transport, rosterId, phaseId);
            CanonicalOptimizerPhaseVerdict verdict = EvaluateOptimizerContext(rosterId, applyIndex);
            CalibratedVerdictAssertions.AssertOptimizerWholeAssetStatus(verdict, phaseRows, expectPassing: true);
            foreach (CanonicalRoleVerdict role in verdict.Roles)
            {
                CalibratedVerdictAssertions.RecordJudgedRole(
                    rosterId,
                    phaseRows[role.RoleIdentifier].RoleKey,
                    role,
                    judgedKeys,
                    actualCounts
                );
            }
        }

        // Then: judged key set equals canonical store rows and every scenario matches calibration-derived counts.
        Assert.NotEmpty(storeByKey);
        Assert.Equal(storeByKey.Keys.Order(StringComparer.Ordinal), judgedKeys.Order(StringComparer.Ordinal));
        CalibratedVerdictAssertions.AssertScenarioCounts(storeRows, actualCounts);
    }

    /// <summary>
    /// Proves the canonical graph judge and inventory assertion helper reject planted finite,
    /// nonfinite, missing-role and shape faults.
    /// </summary>
    /// <param name="defectKind">Kind of planted wrong answer applied to the real candidate pack.</param>
    [Theory]
    [InlineData("finite_bf16_corruption", Label = "graph-finite-bf16")]
    [InlineData("nonfinite_bf16_infinity", Label = "graph-nonfinite-bf16")]
    [InlineData("missing_role", Label = "graph-missing-role")]
    [InlineData("wrong_shape", Label = "graph-wrong-shape")]
    public void ShouldRejectPlantedGraphWrongAnswersWhenFaultIsInjected(string defectKind)
    {
        // Given: a genuine 1b/phase01 capture with one planted candidate fault.
        CanonicalStoredAnswerTransport transport = CanonicalStoredAnswerTransport.Current;
        StoredAnswerCase scenario = transport.GetCase("1b", "bf16");
        StoredAnswerGraphPackCapture capture = CreateRunner().ExecuteGraphPhase(scenario, "phase01");
        byte[] mutatedForward = PlantedCandidateFaults.MutateGraphForwardPack(capture.ForwardPack, defectKind);

        // When: the mutated candidate is submitted to the single canonical graph judge.
        (CanonicalGraphPhaseVerdict? verdict, InvalidOperationException? refusal) = TryCompareGraphPhase(
            transport,
            scenario,
            "phase01",
            mutatedForward,
            capture.BackwardPack
        );

        // Then: the canonical judge and verdict assertion helper reject every planted defect.
        CalibratedVerdictAssertions.AssertPlantedGraphRejection(transport, defectKind, verdict, refusal);
    }

    /// <summary>
    /// Proves control-gap (no_evidence) roles on 1a/phase01 still enforce exact shape and dtype contracts.
    /// </summary>
    /// <param name="defectKind">Either wrong_shape or wrong_dtype applied to a control-gap role.</param>
    [Theory]
    [InlineData("wrong_shape", Label = "control-gap-1a-wrong-shape")]
    [InlineData("wrong_dtype", Label = "control-gap-1a-wrong-dtype")]
    public void ShouldRejectControlGapRoleFaultWhenShapeOrDTypeDiffers(string defectKind)
    {
        // Given: genuine 1a/phase01 capture where the target role is confirmed to be a control-gap role.
        CanonicalStoredAnswerTransport transport = CanonicalStoredAnswerTransport.Current;
        Dictionary<string, CalibratedInventoryEntry> expectedByRole = CalibratedVerdictAssertions.GraphPhaseInventory(
            transport,
            "1a",
            "phase01"
        );
        Assert.False(expectedByRole[Case1AControlGapRole].ControlScreenMet);
        StoredAnswerCase scenario = transport.GetCase("1a", "bf16");
        StoredAnswerGraphPackCapture capture = CreateRunner().ExecuteGraphPhase(scenario, "phase01");
        byte[] mutatedBackward = PlantedCandidateFaults.MutateControlGapBackwardRole(
            capture.BackwardPack,
            Case1AControlGapRole,
            defectKind
        );

        // When: the mutated control-gap pack is evaluated by kamerton_canonical.
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            transport.CompareGraphPhase(scenario, "phase01", capture.ForwardPack, mutatedBackward)
        );

        // Then: kamerton_canonical refuses shape and dtype contradictions on control-gap roles.
        Assert.Contains("exact dtype or shape differs", error.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Proves the canonical optimizer judge and inventory assertion helper reject planted RMS,
    /// exact-zero, cohort-product, update-count and nonfinite faults on genuine candidate members.
    /// </summary>
    /// <param name="defectKind">Kind of planted optimizer candidate fault.</param>
    /// <param name="expectedReason">Expected canonical failure reason or refusal fragment.</param>
    [Theory]
    [InlineData("master_rms", "normwise_limit", Label = "optimizer-master-rms")]
    [InlineData("exact_zero_moment", "exact_zero", Label = "optimizer-exact-zero")]
    [InlineData("cohort_beta_product", "exact_cohort_product", Label = "optimizer-cohort-product")]
    [InlineData("wrong_update_count", "exact_update_count", Label = "optimizer-update-count")]
    [InlineData("nonfinite_master", "non-finite", Label = "optimizer-nonfinite")]
    public void ShouldRejectPlantedOptimizerWrongAnswersWhenFaultIsInjected(string defectKind, string expectedReason)
    {
        // Given: genuine 1-adv/apply01 checkpoint members with one planted fault.
        CanonicalStoredAnswerTransport transport = CanonicalStoredAnswerTransport.Current;
        StoredAnswerCase scenario = transport.GetCase("1-adv", "bf16");
        CanonicalOptimizerMembers baseline = CreateRunner().ExecuteOptimizerApply(scenario, 1u);
        CanonicalOptimizerMembers mutated = PlantedCandidateFaults.MutateOptimizerMembers(baseline, defectKind);

        // When: the mutated optimizer members are submitted to the single canonical optimizer judge.
        (CanonicalOptimizerPhaseVerdict? verdict, InvalidOperationException? refusal) = TryCompareOptimizerPhase(
            transport,
            scenario,
            1u,
            mutated
        );

        // Then: the canonical judge and verdict helper reject the fault with the exact expected reason.
        CalibratedVerdictAssertions.AssertPlantedOptimizerRejection(
            transport,
            defectKind,
            expectedReason,
            verdict,
            refusal
        );
    }

    private static (CanonicalGraphPhaseVerdict? Verdict, InvalidOperationException? Refusal) TryCompareGraphPhase(
        CanonicalStoredAnswerTransport transport,
        StoredAnswerCase scenario,
        string phaseId,
        byte[] forwardPack,
        byte[] backwardPack
    )
    {
        try
        {
            return (transport.CompareGraphPhase(scenario, phaseId, forwardPack, backwardPack), null);
        }
        catch (InvalidOperationException refusal)
        {
            return (null, refusal);
        }
    }

    private static (
        CanonicalOptimizerPhaseVerdict? Verdict,
        InvalidOperationException? Refusal
    ) TryCompareOptimizerPhase(
        CanonicalStoredAnswerTransport transport,
        StoredAnswerCase scenario,
        uint applyIndex,
        CanonicalOptimizerMembers members
    )
    {
        try
        {
            return (transport.CompareOptimizerPhase(scenario, applyIndex, members), null);
        }
        catch (InvalidOperationException refusal)
        {
            return (null, refusal);
        }
    }

    private CanonicalGraphPhaseVerdict EvaluateGraphContext(string rosterId, string phaseId)
    {
        string cacheKey = GetType().FullName + ":" + rosterId + ":" + phaseId;
        return GraphVerdictCache.GetOrAdd(cacheKey, _ =>
        {
            CanonicalStoredAnswerTransport transport = CanonicalStoredAnswerTransport.Current;
            StoredAnswerCase scenario = transport.GetCase(rosterId, "bf16");
            StoredAnswerGraphPackCapture capture = CreateRunner().ExecuteGraphPhase(scenario, phaseId);
            return transport.CompareGraphPhase(scenario, phaseId, capture.ForwardPack, capture.BackwardPack);
        });
    }

    private CanonicalOptimizerPhaseVerdict EvaluateOptimizerContext(string rosterId, uint applyIndex)
    {
        string cacheKey = GetType().FullName + ":" + rosterId + ":" + applyIndex.ToString(CultureInfo.InvariantCulture);
        return OptimizerVerdictCache.GetOrAdd(cacheKey, _ =>
        {
            CanonicalStoredAnswerTransport transport = CanonicalStoredAnswerTransport.Current;
            StoredAnswerCase scenario = transport.GetCase(rosterId, "bf16");
            CanonicalOptimizerMembers members = CreateRunner().ExecuteOptimizerApply(scenario, applyIndex);
            return transport.CompareOptimizerPhase(scenario, applyIndex, members);
        });
    }
}
