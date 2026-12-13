using System;
using System.Collections.Generic;
using Kamerton.Diagnostics;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;

namespace Kamerton.TestSupport.Selftest;

/// <summary>
/// Checks captured optimizer state and its comparison policy without invoking an engine.
/// </summary>
internal static class OptimizerInventoryAssertions
{
    internal static void AssertCapturedState(
        RetainedSelftestCase fixture,
        OptimizerSelftestObservation observed,
        OptimizerSelftestObservation golden,
        uint index,
        bool hybrid
    )
    {
        Assert.Equal(
            observed.NumericalState.Inventory.GetArrayLength(),
            golden.NumericalState.Inventory.GetArrayLength()
        );
        Assert.Equal(
            RetainedOptimizerSelftestState.ReadGolden(fixture, index).State.Identity.Sha256,
            golden.StoredOptimizerState.Sha256
        );
        Assert.Equal(hybrid ? 38 : 47, observed.NumericalState.Inventory.GetArrayLength());
        Assert.All(observed.NumericalState.Inventory.EnumerateArray(), record =>
            Assert.Equal(1, record.GetProperty("dtype_code").GetInt32())
        );
        Assert.Contains(observed.NumericalState.Inventory.EnumerateArray(), record =>
            record.GetProperty("name").GetString() == "optimizer_state.first_beta_product"
        );
        Assert.Contains(observed.NumericalState.Inventory.EnumerateArray(), record =>
            record.GetProperty("name").GetString() == "optimizer_state.second_beta_product"
        );
        Assert.True(observed.StoredOptimizerState.Inventory.GetArrayLength() > 0);
        Assert.NotEqual(
            RetainedOptimizerSelftestStep.Read(fixture, index).State.Identity.Sha256,
            observed.StoredOptimizerState.Sha256
        );
        if (hybrid)
        {
            Assert.Contains(observed.StoredOptimizerState.Inventory.EnumerateArray(), record =>
                record.GetProperty("dtype_code").GetInt32() != 1
            );
        }
    }

    internal static void AssertComparisonPolicy(
        RetainedSelftestCase fixture,
        OptimizerSelftestObservation observed,
        OptimizerSelftestObservation golden,
        bool hybrid
    )
    {
        ElementaryEnvelopeCatalog catalog = OptimizerSelftestFixture.ReadEnvelopeCatalog();
        ToleranceComparisonResult result = RetainedOptimizerComparison.Compare(
            fixture,
            observed,
            golden,
            new ComparisonSequence<ElementaryRouteBinding>([]),
            catalog
        );
        ComparisonNoEvidence refused = Assert.IsType<ComparisonNoEvidence>(result);
        Assert.Equal("unresolved_elementary_function_envelope", refused.ReasonId);
        Assert.NotEmpty(refused.DetailIds);
        string role =
            "apply"
            + observed.ApplyIndex.ToString("D2", System.Globalization.CultureInfo.InvariantCulture)
            + "_optimizer_tolerance";
        RetainedTolerancePlan plan = RetainedTolerancePlan.Optimizer(
            fixture.ReadArtifact(role, "kamerton:tolerance:1.0", "application/json")
        );
        Assert.Equal(hybrid ? 38 : 47, plan.Contracts.Count);
        Assert.Equal((ulong)observed.ApplyIndex, plan.ExactUpdateCount);
        Assert.All(plan.Contracts, contract => Assert.Equal("fp32", contract.NumericMode));
    }

    internal static ToleranceComparisonResult CompareMutation(
        RetainedTolerancePlan plan,
        SnapshotArtifactSource numericalState,
        string mutation,
        Func<ElementaryEnvelopeCatalog> readCatalog
    )
    {
        Dictionary<string, ComparisonTensor> expected = ComparisonTensorPacks.Read(numericalState, static name => name);
        Dictionary<string, ComparisonTensor> candidate = [with(expected)];
        string id = plan.Contracts[0].ComparisonId;
        switch (mutation)
        {
            case "missing-role":
                candidate.Remove(id);
                break;
            case "extra-role":
                candidate.Add("unselected_state", expected[id]);
                break;
            case "wrong-shape":
                candidate[id] = expected[id] with { Shape = new ComparisonSequence<ulong>([]) };
                break;
            default:
                throw new ArgumentException("Unknown numerical inventory mutation.");
        }

        return plan.Compare(expected, candidate, new ComparisonSequence<ElementaryRouteBinding>([]), readCatalog(), 1);
    }

    internal static void AssertRefused(RetainedTolerancePlan plan, string mutation, ToleranceComparisonResult result)
    {
        ComparisonNoEvidence refused = Assert.IsType<ComparisonNoEvidence>(result);
        Assert.Equal(
            mutation == "wrong-shape" ? "comparison_tensor_contract" : "comparison_role_closure",
            refused.ReasonId
        );
        Assert.NotEmpty(refused.DetailIds);
        Assert.Equal(1UL, plan.ExactUpdateCount);
    }
}
