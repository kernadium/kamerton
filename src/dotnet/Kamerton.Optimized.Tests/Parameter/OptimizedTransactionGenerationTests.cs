using System;
using System.Globalization;
using System.Linq;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Parameter;

/// <summary>
/// Native transactions separate immutable content from committed generation and exact owner authority.
/// </summary>
public sealed class OptimizedTransactionGenerationTests
{
    /// <summary>
    /// Frozen commits preserve all parameter bits but advance generation, including after checkpoint continuation.
    /// </summary>
    [Fact]
    public void ShouldAdvanceFreshGenerationsWhenFrozenParametersRemainIdentical()
    {
        // Given: Two equivalent owners and a checkpoint of the initial complete state.
        OptimizedExecution<float> native = Training<float>();
        OptimizedExecution<float> resumed = Training<float>();
        OptimizedTrainingSnapshot<float> before = Owner(native).Snapshot;
        string[] frozen = Frozen(native);
        using OptimizedExecutionCheckpoint initial = native.DumpState();
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);

        // When: A byte-identical commit is resumed and both owners execute the next frozen commit.
        _ = native.TrainStep(Workload(input), input, Target<float>(false), "first", frozen);
        OptimizedTrainingSnapshot<float> first = Owner(native).Snapshot;
        using OptimizedExecutionCheckpoint saved = native.DumpState();
        _ = resumed.LoadState(saved);
        _ = native.TrainStep(Workload(input), input, Target<float>(false), "next-native", frozen);
        _ = resumed.TrainStep(Workload(input), input, Target<float>(false), "next-resumed", frozen);
        OptimizedTrainingSnapshot<float> second = Owner(native).Snapshot;

        // Then: Content remains exact, transaction generations advance, and continuation reproduces the same next
        // authority.
        Assert.Equal(before.Parameters.Fingerprint, first.Parameters.Fingerprint);
        Assert.Equal(first.Parameters.Fingerprint, second.Parameters.Fingerprint);
        Assert.NotEqual(before.Parameters.ParameterGenerationId, first.Parameters.ParameterGenerationId);
        Assert.NotEqual(first.Parameters.ParameterGenerationId, second.Parameters.ParameterGenerationId);
        Assert.Equal(second.Parameters.ParameterGenerationId, resumed.Snapshot.ParameterGenerationId);
        Assert.Equal(2UL, second.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(
            PersistedExecutionInputs.ReadMember(initial.OpenParameters),
            PersistedExecutionInputs.ReadMember(saved.OpenParameters)
        );
        Assert.Equal(
            before.OptimizerState.CohortAges.FirstBetaProduct.ToArray(),
            second.OptimizerState.CohortAges.FirstBetaProduct.ToArray()
        );
        Assert.Equal(
            before.OptimizerState.CohortAges.SecondBetaProduct.ToArray(),
            second.OptimizerState.CohortAges.SecondBetaProduct.ToArray()
        );
    }

    /// <summary>
    /// Direct native optimizer adoption also rejects foreign and previously committed source registries.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "foreign-identical-source")]
    [InlineData(true, Label = "stale-frozen-source")]
    public void ShouldPreserveOwnerAndCacheWhenGradientRegistryDoesNotOwnCurrentState(bool stale)
    {
        // Given: Gradients whose content is identical but whose immutable registry does not own the destination.
        OptimizedExecution<float> native = Training<float>();
        OptimizedTrainingState<float> owner = Owner(native);
        OptimizedParameterRegistry source = stale
            ? owner.Snapshot.Parameters
            : Owner(Training<float>()).Snapshot.Parameters;
        OptimizedGradientRegistry gradients = Gradients(source, 0.0F);
        FreezeSelection frozen = FreezeSelection.Create(
            OptimizerCohortLayout.Create(ParameterShapePlan.Create(native.ModelConfiguration)),
            Frozen(native)
        );
        if (stale)
        {
            _ = owner.ApplyOptimizer(gradients, frozen);
        }

        OptimizedTrainingSnapshot<float> before = owner.Snapshot;
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedGraphForwardResult<float> forward = before.Engine.Forward(Workload(input), input, "retained");

        // When: The internal owner receives the foreign or stale gradient registry directly.
        Assert.Throws<OptimizerException>(() => owner.ApplyOptimizer(gradients, frozen));

        // Then: No state changes and the still-current activation cache remains usable.
        Assert.Same(before, owner.Snapshot);
        Assert.NotNull(
            before.Engine.Backward(Workload(input), forward.ActivationCache, Target<float>(false), "retained")
        );
        Assert.Equal(source.Fingerprint, before.Parameters.Fingerprint);
    }

    /// <summary>
    /// Native transaction context distinguishes gradients even when complete freezing hides their numerical effect.
    /// </summary>
    [Fact]
    public void ShouldBindGradientAuthorityWhenFrozenCandidateBytesAreEqual()
    {
        // Given: Equivalent source owners and two finite gradient contents under the same fully frozen selection.
        OptimizedExecution<float> first = Training<float>();
        OptimizedExecution<float> second = Training<float>();
        FreezeSelection frozen = FreezeSelection.Create(
            OptimizerCohortLayout.Create(ParameterShapePlan.Create(first.ModelConfiguration)),
            Frozen(first)
        );

        // When: Both updates succeed without changing any primary parameter bytes.
        OptimizedTrainingSnapshot<float> left = Owner(first)
            .ApplyOptimizer(Gradients(Owner(first).Snapshot.Parameters, 0.0F), frozen);
        OptimizedTrainingSnapshot<float> right = Owner(second)
            .ApplyOptimizer(Gradients(Owner(second).Snapshot.Parameters, 1.0F), frozen);

        // Then: Content identity agrees but the different authenticated native transactions do not alias.
        Assert.Equal(left.Parameters.Fingerprint, right.Parameters.Fingerprint);
        Assert.NotEqual(left.Parameters.ParameterGenerationId, right.Parameters.ParameterGenerationId);
        Assert.Equal(left.Parameters.ParameterGenerationId.Value, left.OptimizerState.ParameterGenerationId.Value);
        Assert.Equal(right.Parameters.ParameterGenerationId.Value, right.OptimizerState.ParameterGenerationId.Value);
    }

    private static OptimizedGradientRegistry Gradients(OptimizedParameterRegistry source, float value)
    {
        return OptimizedGradientRegistry.Create(
            source,
            source.ToDictionary(
                entry => entry.Name.CanonicalName,
                entry => new FloatTensor<float>(
                    Enumerable.Repeat(value, checked((int)entry.Tensor.Descriptor.Shape.ElementCount)).ToArray(),
                    entry.Tensor.Descriptor.Shape
                ),
                StringComparer.Ordinal
            )
        );
    }

    private static string[] Frozen(OptimizedExecution<float> native)
    {
        ulong count = OptimizerCohortLayout.Create(ParameterShapePlan.Create(native.ModelConfiguration)).CohortCount;
        return
        [
            .. Enumerable.Range(0, checked((int)count)).Select(value => value.ToString(CultureInfo.InvariantCulture)),
        ];
    }
}
