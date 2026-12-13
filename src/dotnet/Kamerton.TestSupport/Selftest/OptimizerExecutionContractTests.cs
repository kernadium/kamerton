using System;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.TestSupport.Selftest;

/// <summary>Optimizer behavior required of every native .NET route on the retained selftest cases.</summary>
public abstract class OptimizerExecutionContractTests
{
    private readonly Func<bool, ExecutionConfiguration> selectRoute;
    private readonly Func<
        RetainedSelftestCase,
        ExecutionConfiguration,
        uint,
        OptimizerSelftestObservation
    > executeApply;
    private readonly Func<RetainedSelftestCase, ExecutionConfiguration, uint, OptimizerSelftestObservation> readGolden;
    private readonly Func<RetainedSelftestCase, ExecutionConfiguration, OptimizerSelftestObservation[]> executeSequence;

    private protected OptimizerExecutionContractTests(
        Func<bool, ExecutionConfiguration> selectRoute,
        Func<RetainedSelftestCase, ExecutionConfiguration, uint, OptimizerSelftestObservation> executeApply,
        Func<RetainedSelftestCase, ExecutionConfiguration, uint, OptimizerSelftestObservation> readGolden,
        Func<RetainedSelftestCase, ExecutionConfiguration, OptimizerSelftestObservation[]> executeSequence
    )
    {
        this.selectRoute = selectRoute;
        this.executeApply = executeApply;
        this.readGolden = readGolden;
        this.executeSequence = executeSequence;
    }

    /// <summary>
    /// Runs actual graph/backward/updates and reset on one live owner, without reading any later starting or expected
    /// state.
    /// </summary>
    /// <param name="bfloat16">Whether native compute storage uses bf16.</param>
    /// <param name="hybrid">Whether native moments use the hybrid-q8 optimizer.</param>
    [Theory]
    [InlineData(false, false, Label = "fp32-adamw32")]
    [InlineData(false, true, Label = "fp32-hybrid-q8")]
    [InlineData(true, false, Label = "bf16-adamw32")]
    [InlineData(true, true, Label = "bf16-hybrid-q8")]
    public void ShouldRetainOneLiveTrajectoryWhenFourLogicalBatchesAndDeclaredResetExecute(bool bfloat16, bool hybrid)
    {
        // Given: retained logical inputs and initial state; every later starting/expected payload is forbidden.
        RetainedSelftestCase fixture = OptimizerSelftestFixture.ReadCase(bfloat16, hybrid, inputsOnly: true);
        ExecutionConfiguration route = selectRoute(bfloat16);

        // When: one native owner computes all gradients and updates, resetting selected neurons after apply two.
        OptimizerSelftestObservation[] observed = executeSequence(fixture, route);
        try
        {
            // Then: all four actual captures survive, the reset adds no update, and no golden state or gradient was
            // read.
            Assert.Equal(4, observed.Length);
            for (int index = 0; index < observed.Length; index++)
            {
                Assert.Equal((uint)index + 1, observed[index].ApplyIndex);
                Assert.Equal((ulong)index + 1, observed[index].UpdateCount);
                Assert.Equal(hybrid ? 38 : 47, observed[index].NumericalState.Inventory.GetArrayLength());
                Assert.True(observed[index].StoredOptimizerState.ByteCount > 0);
            }
            Assert.Equal(4, observed.Select(item => item.StoredOptimizerState.Sha256).Distinct().Count());
            RetainedSelftestCase comparison = OptimizerSelftestFixture.ReadCase(bfloat16, hybrid);
            foreach (OptimizerSelftestObservation observation in observed)
            {
                CompareCurrentPolicy(comparison, route, observation, hybrid);
            }
            RetainedSelftestArtifact eventArtifact = fixture.ReadArtifact(
                "neuron_reset_event",
                ProtocolConstants.ContractId,
                "application/json"
            );
            NeuronResetEvent reset = NeuronResetEventCodec.Decode(
                eventArtifact.CopyBytes(),
                eventArtifact.Identity.Sha256
            );
            int cohort = checked((int)Assert.Single(reset.SelectedSlices).UpdateCohortOrdinal);
            foreach (
                string site in new[] { "optimizer_state.first_beta_product", "optimizer_state.second_beta_product" }
            )
            {
                double[] ages =
                [
                    .. observed.Select(item =>
                        ComparisonTensorPacks.Read(item.NumericalState, static name => name)[site].Values[cohort]
                    ),
                ];
                Assert.Equal(ages[0], ages[1]); // The second apply freezes this cohort.
                Assert.Equal(ages[0], ages[2]); // Reset makes the third apply its first active update again.
                Assert.True(ages[3] < ages[2]); // The fourth apply advances the actual post-reset age.
            }
        }
        finally
        {
            foreach (OptimizerSelftestObservation observation in observed)
            {
                observation.Dispose();
            }
        }
    }

    /// <summary>Executes every retained apply, including the frozen cohort and post-reset lineage.</summary>
    /// <param name="bfloat16">Whether the selected route uses bf16 compute storage.</param>
    /// <param name="hybrid">Whether the admitted native optimizer stores eligible moments in q8.</param>
    [Theory]
    [InlineData(false, false, Label = "fp32-adamw32")]
    [InlineData(false, true, Label = "fp32-hybrid-q8")]
    [InlineData(true, false, Label = "bf16-adamw32")]
    [InlineData(true, true, Label = "bf16-hybrid-q8")]
    public void ShouldEmitEveryActualOptimizerStateWhenFourRetainedAppliesExecute(bool bfloat16, bool hybrid)
    {
        // Given: the exact retained case and explicitly selected ordinary route
        RetainedSelftestCase fixture = OptimizerSelftestFixture.ReadCase(bfloat16, hybrid);
        ExecutionConfiguration route = selectRoute(bfloat16);

        // When: each apply resumes its authenticated starting state and consumes its input gradient
        for (uint index = 1; index <= 4; index++)
        {
            using OptimizerSelftestObservation observed = executeApply(fixture, route, index);
            using OptimizerSelftestObservation golden = readGolden(fixture, route, index);

            // Then: all numerical leaves and actual physical state are captured, with exact update count
            Assert.Equal(index, observed.ApplyIndex);
            Assert.Equal((ulong)index, observed.UpdateCount);
            Assert.Equal((ulong)index, golden.UpdateCount);
            CompareCurrentPolicy(fixture, route, observed, hybrid);
            OptimizerInventoryAssertions.AssertCapturedState(fixture, observed, golden, index, hybrid);
        }
    }

    /// <summary>Rejects mode contradiction rather than executing a fallback optimizer route.</summary>
    [Fact]
    public void ShouldRejectRetainedNumericModeMismatchWhenSelectedRouteDiffers()
    {
        // Given: a retained bf16 optimizer case on an explicitly fp32 route
        RetainedSelftestCase fixture = OptimizerSelftestFixture.ReadCase(true, false);

        // When: source admission joins contradictory metadata
        void Execute()
        {
            _ = executeApply(fixture, selectRoute(false), 1);
        }

        // Then: no update or comparison result is fabricated
        Assert.Throws<JsonException>(Execute);
        Assert.Throws<JsonException>(() => executeSequence(fixture, selectRoute(false)));
    }

    /// <summary>Refuses a nonexistent fifth apply instead of silently shortening the denominator.</summary>
    [Fact]
    public void ShouldRejectMissingApplyWhenCallerSelectsOutsideRetainedFourStepInventory()
    {
        // Given: the complete four-apply case
        RetainedSelftestCase fixture = OptimizerSelftestFixture.ReadCase(false, false);

        // When: the caller asks for an absent step
        void Execute()
        {
            _ = executeApply(fixture, selectRoute(false), 5);
        }

        // Then: the absent step is explicit, never an empty successful observation
        Assert.Throws<ArgumentOutOfRangeException>(Execute);
    }

    private void CompareCurrentPolicy(
        RetainedSelftestCase fixture,
        ExecutionConfiguration route,
        OptimizerSelftestObservation observed,
        bool hybrid
    )
    {
        using OptimizerSelftestObservation golden = readGolden(fixture, route, observed.ApplyIndex);
        OptimizerInventoryAssertions.AssertComparisonPolicy(fixture, observed, golden, hybrid);
    }

    /// <summary>
    /// Rejects incomplete or contradictory actual numerical state before an unresolved route can conceal the defect.
    /// </summary>
    /// <param name="mutation">One adjacent actual numerical inventory defect.</param>
    [Theory]
    [InlineData("missing-role", Label = "missing-role")]
    [InlineData("extra-role", Label = "extra-role")]
    [InlineData("wrong-shape", Label = "wrong-shape")]
    public void ShouldRefuseOptimizerEvidenceWhenActualNumericalInventoryIsIncomplete(string mutation)
    {
        // Given: a complete retained optimizer asset and an independently decoded native reference capture.
        RetainedSelftestCase fixture = OptimizerSelftestFixture.ReadCase(false, false);
        RetainedTolerancePlan plan = RetainedTolerancePlan.Optimizer(
            fixture.ReadArtifact("apply01_optimizer_tolerance", "kamerton:tolerance:1.0", "application/json")
        );
        using OptimizerSelftestObservation golden = readGolden(fixture, selectRoute(false), 1);
        // When: existing role/shape admission runs with the retained catalog, without any claimed engine envelope.
        ToleranceComparisonResult result = OptimizerInventoryAssertions.CompareMutation(
            plan,
            golden.NumericalState,
            mutation,
            OptimizerSelftestFixture.ReadEnvelopeCatalog
        );

        // Then: the exact closure/shape defect remains missing evidence, never an empty or numerical PASS.
        OptimizerInventoryAssertions.AssertRefused(plan, mutation, result);
    }

    /// <summary>
    /// Reference evidence must itself match the selected asset's exact apply and update-count identity.
    /// </summary>
    /// <param name="wrongApply">Whether the reference selects another apply rather than another count.</param>
    [Theory]
    [InlineData(false, Label = "wrong-count")]
    [InlineData(true, Label = "wrong-apply")]
    public void ShouldRejectOptimizerReferenceWhenExactApplyOrCountContradictsAsset(bool wrongApply)
    {
        // Given: complete authentic reference bytes with one adjacent contradictory observation metadata value.
        RetainedSelftestCase fixture = OptimizerSelftestFixture.ReadCase(false, false);
        using OptimizerSelftestObservation golden = readGolden(fixture, selectRoute(false), 1);
        OptimizerSelftestObservation changed = wrongApply
            ? golden with
            {
                ApplyIndex = 2,
            }
            : golden with
            {
                UpdateCount = 2,
            };

        // When: the actual/reference/asset join attempts to bind contradictory exact evidence.
        System.Exception? error = Record.Exception(() =>
            RetainedOptimizerComparison.Compare(
                fixture,
                golden,
                changed,
                new ComparisonSequence<ElementaryRouteBinding>([]),
                OptimizerSelftestFixture.ReadEnvelopeCatalog()
            )
        );

        // Then: the exact contradiction is refused before any numerical or unresolved-route verdict is issued.
        Assert.NotNull(error);
        if (wrongApply)
        {
            Assert.IsType<System.ArgumentException>(error);
        }
        else
        {
            Assert.IsType<JsonException>(error);
        }
    }
}
