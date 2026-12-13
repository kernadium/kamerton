using System;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TestSupport.Execution;
using Kamerton.TestSupport.Optimizer;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Native reset preserves typed graph ownership and the existing reset transaction.</summary>
public sealed class OptimizedExecutionResetTests : TrainingMatrixSuite
{
    /// <summary>
    /// Exercises real reset material and nonfresh moments across both storage and optimizer representations.
    /// </summary>
    protected override void AssertTrainingMatrixCase(bool bfloat16, bool crossEntropy, bool hybrid)
    {
        // Given: A closed storage/loss/optimizer combination and existing graph/optimizer test values.
        // When: The typed helper performs two real native resets and existing runner resets.
        if (bfloat16)
        {
            VerifyReset<BFloat16>(crossEntropy, hybrid);
        }
        else
        {
            VerifyReset<float>(crossEntropy, hybrid);
        }

        // Then: The helper checks primary/moment bits, ledger/event identity, typed compute and stale authority.
    }

    /// <summary>
    /// The native method builds reset authority from the current registry, not a saved equal-content owner.
    /// </summary>
    [Fact]
    public void ShouldResetCurrentOwnerWhenFrozenUpdatePreservesPrimaryBits()
    {
        // Given: A completed all-frozen update with unchanged primary content and new registry ownership.
        OptimizedExecution<float> native = Training<float>();
        OptimizedExecutionSnapshot before = native.Snapshot;
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionBackwardResult<float> gradients = native.Backward(
            Workload(Target<float>(false), false),
            native.Forward(
                Workload(input, false),
                input,
                "gradients",
                ForwardTarget(input, false),
                retainActivationCache: true
            ),
            Target<float>(false),
            "gradients"
        );
        int count = checked(
            (int)OptimizerCohortLayout.Create(ParameterShapePlan.Create(native.ModelConfiguration)).CohortCount
        );
        string[] frozen = [.. Enumerable.Range(0, count).Select(value => value.ToString(CultureInfo.InvariantCulture))];
        OptimizedExecutionSnapshot updated = native.ApplyOptimizer(gradients, frozen);
        Assert.NotEqual(before.ParameterGenerationId, updated.ParameterGenerationId);
        foreach (string name in before.Parameters.Keys)
        {
            Assert.Equal(before.Parameters[name].Values.ToArray(), updated.Parameters[name].Values.ToArray());
        }

        // When: A native reset captures this newly adopted owner internally.
        OptimizedExecutionSnapshot reset = native.ResetNeurons(
            [new NeuronCoordinate(0, 1)],
            OptimizerFacadeTestContext.ActionSha256
        );

        // Then: Reset succeeds without another optimizer-age increment and old gradients remain refused.
        Assert.Equal(1UL, reset.UpdateCount);
        Assert.NotEqual(before.ParameterGenerationId, reset.ParameterGenerationId);
        Assert.Equal(1, Owner(native).Snapshot.GenerationLedger.GetGenerationOrZero(new NeuronCoordinate(0, 1)));
        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(gradients));
    }

    /// <summary>Reset requires a real optimizer owner and nonnull required arguments.</summary>
    [Fact]
    public void ShouldRefuseWithoutMutationWhenResetHasNoTrainingStateOrRequiredArguments()
    {
        // Given: A graph-only native instance and a separate training lineage.
        OptimizedExecution<float> graph = OptimizedExecution.CreateGraph<float>(
            Model(),
            Execution<float>(),
            Parameters(Model())
        );
        OptimizedExecution<float> native = Training<float>();
        OptimizedTrainingSnapshot<float> before = Owner(native).Snapshot;

        // When: Reset is requested without an optimizer or a required argument.
        Assert.Throws<InvalidOperationException>(() =>
            graph.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256)
        );
        Assert.Throws<ArgumentNullException>(() => native.ResetNeurons(null!, OptimizerFacadeTestContext.ActionSha256));
        Assert.Throws<ArgumentNullException>(() => native.ResetNeurons([new NeuronCoordinate(0, 1)], null!));

        // Then: State remains unchanged and graph-only prediction remains available.
        Assert.Same(before, Owner(native).Snapshot);
        Assert.Null(graph.Snapshot.UpdateCount);
        Assert.NotNull(
            graph.Predict(
                new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                    checked((int)View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2).Descriptor.Shape[0]),
                    null
                ),
                View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2),
                "after-refusal"
            )
        );
    }

    private static void VerifyReset<TStorage>(bool crossEntropy, bool hybrid)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // Given: One real step produces nonfresh moments; hybrid block matrices have 4096 elements.
        ModelConfiguration model = new(2, hybrid ? 64 : 2, hybrid ? 64 : 3, 1, 2, true, 1.0E-6);
        OptimizerConfiguration optimizer = hybrid
            ? OptimizerFacadeTestContext.HybridOptimizer()
            : OptimizerFacadeTestContext.Optimizer();
        ConfigurationRecord configuration = ConfigurationValidator.Validate(
            new ConfigurationCandidate(ConfigurationRecord.ContractId, model, null, optimizer, Execution<TStorage>())
        );
        OptimizedExecution<TStorage> native = InitializedTraining<TStorage>(model, Execution<TStorage>(), optimizer);
        TensorViewBinding input = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        TensorViewBinding target = Target<TStorage>(crossEntropy);
        _ = native.TrainStep(Workload(input, crossEntropy), input, target, "warmup");
        OptimizedTrainingState<TStorage> owner = Owner(native);
        OptimizedTrainingSnapshot<TStorage> before = owner.Snapshot;
        OptimizedExecutionSnapshot retained = native.Snapshot;
        float[][] retainedValues = [.. retained.Parameters.Values.Select(tensor => tensor.Values.ToArray())];
        OptimizedTrainingState<TStorage> reference = new(
            configuration,
            before.Parameters,
            before.OptimizerState,
            before.GenerationLedger,
            before.InitializationRecord
        );
        string? policy = crossEntropy ? OptimizerFacadeTestContext.ConfigurationSha256 : null;
        OptimizedExecutionSnapshot? retainedReset = null;

        // When: The non-friend consumer and the existing internal runner each reset the same neuron twice.
        for (int generation = 1; generation <= 2; generation++)
        {
            OptimizedExecutionBackwardResult<TStorage> gradients = Gradients(native, input, target, crossEntropy);
            OptimizedExecutionForwardResult<TStorage> cache = native.Forward(
                Workload(input, crossEntropy),
                input,
                "retained",
                ForwardTarget(input, crossEntropy),
                retainActivationCache: true
            );
            OptimizedExecutionSnapshot actual = OptimizedExecutionPublicConsumer.ResetOne(
                native,
                OptimizerFacadeTestContext.ActionSha256,
                policy
            );
            _ = reference.Reset(OptimizedResetAssertions.ResetRequest(configuration, reference.Snapshot, policy));

            // Then: Complete state and subsequent typed compute agree; old forward and gradient authority refuse.
            OptimizedResetAssertions.AssertSnapshot(reference.Snapshot, owner.Snapshot);
            Assert.Equal(reference.Snapshot.Parameters.ParameterGenerationId, actual.ParameterGenerationId);
            Assert.Equal(1UL, actual.UpdateCount);
            Assert.Equal(generation, owner.Snapshot.GenerationLedger.GetGenerationOrZero(new NeuronCoordinate(0, 1)));
            Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(gradients));
            Assert.Equal(
                KernelException.StaleOrMissingCache,
                Assert
                    .Throws<KernelException>(() =>
                        native.Backward(Workload(target, crossEntropy), cache, target, "retained")
                    )
                    .Code
            );
            OptimizedExecution<TStorage> rebuilt = OptimizedExecution.CreateGraph<TStorage>(
                model,
                Execution<TStorage>(),
                actual.Parameters
            );
            Assert.Equal(PredictionBytes(rebuilt, input), PredictionBytes(native, input));
            retainedReset = actual;
        }

        float[] resetValues = retainedReset!.Parameters["blocks.00000000.up_projection.weight"].Values.ToArray();
        _ = native.TrainStep(Workload(input, crossEntropy), input, target, "after-reset");
        Assert.Equal(2UL, native.Snapshot.UpdateCount);
        Assert.Equal(1UL, retainedReset.UpdateCount);
        Assert.Equal(resetValues, retainedReset.Parameters["blocks.00000000.up_projection.weight"].Values.ToArray());
        Assert.Equal(retainedValues, [.. retained.Parameters.Values.Select(tensor => tensor.Values.ToArray())]);
        Assert.Empty(before.GenerationLedger.NeuronResetGenerationEntries);
    }

    /// <summary>
    /// One backward over a fresh retained forward, so the gradients belong to the current generation.
    /// </summary>
    private static OptimizedExecutionBackwardResult<TStorage> Gradients<TStorage>(
        OptimizedExecution<TStorage> native,
        TensorViewBinding input,
        TensorViewBinding target,
        bool crossEntropy
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return native.Backward(
            Workload(target, crossEntropy),
            native.Forward(
                Workload(input, crossEntropy),
                input,
                "gradients",
                ForwardTarget(input, crossEntropy),
                retainActivationCache: true
            ),
            target,
            "gradients"
        );
    }

    /// <summary>The raw bytes of a prediction-only pass, for comparing two owners bit for bit.</summary>
    private static byte[] PredictionBytes<TStorage>(OptimizedExecution<TStorage> execution, TensorViewBinding input)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return MemoryMarshal
            .AsBytes(
                execution
                    .Predict(
                        new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                            checked((int)input.Descriptor.Shape[0]),
                            null
                        ),
                        input,
                        "prediction"
                    )
                    .Values
            )
            .ToArray();
    }
}

/// <summary>Refusal admission checks for optimized native neuron reset.</summary>
public sealed class OptimizedExecutionResetAdmissionTests : ExecutionResetAdmissionSuite
{
    internal override string ValidActionIdentity => OptimizerFacadeTestContext.ActionSha256;

    internal override ResetAdmissionFixture CreateResetAdmissionFixture()
    {
        OptimizedExecution<BFloat16> native = Training<BFloat16>();
        OptimizedTrainingState<BFloat16> owner = Owner(native);
        OptimizedTrainingSnapshot<BFloat16> before = owner.Snapshot;
        TensorViewBinding input = View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        TensorViewBinding target = Target<BFloat16>(false);
        WorkloadConfiguration workload = Workload(target, false);
        TensorViewBinding forwardTarget = ForwardTarget(input, false);
        OptimizedExecutionBackwardResult<BFloat16> gradients = native.Backward(
            workload,
            native.Forward(workload, input, "gradients", forwardTarget, retainActivationCache: true),
            target,
            "gradients"
        );
        OptimizedExecutionForwardResult<BFloat16> cache = native.Forward(
            workload,
            input,
            "retained",
            forwardTarget,
            retainActivationCache: true
        );
        return new ResetAdmissionFixture(
            (coordinates, action, policy) => _ = native.ResetNeurons(coordinates, action, policy),
            () =>
            {
                Assert.Same(before, owner.Snapshot);
                Assert.NotNull(native.Backward(workload, cache, target, "retained"));
                Assert.Equal(1UL, native.ApplyOptimizer(gradients).UpdateCount);
            }
        );
    }
}
