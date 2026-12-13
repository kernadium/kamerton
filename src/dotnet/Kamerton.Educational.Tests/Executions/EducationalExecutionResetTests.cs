using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Neurons;
using Kamerton.Educational.Runner.Strict;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using Kamerton.Educational.Tests.Tensor.View;
using Kamerton.TestSupport.Execution;
using Kamerton.TestSupport.Optimizer;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Native neuron reset reuses the existing reset transaction without exposing mutable state.</summary>
public sealed class EducationalExecutionResetTests : TrainingMatrixSuite
{
    /// <summary>
    /// Real reset material, optimizer moments and generation ledgers agree through both runner entrypoints.
    /// </summary>
    protected override void AssertTrainingMatrixCase(bool bfloat16, bool crossEntropy, bool hybrid)
    {
        // Given: A trained native lineage with nonfresh moments, including physically eligible q8 block projections.
        ModelConfiguration model = hybrid ? new ModelConfiguration(2, 64, 64, 1, 2, true, 1.0E-6) : Model();
        AdmittedConfiguration configuration = EducationalExecutionTestContext.Configuration(
            model,
            EducationalExecutionTestContext.Optimizer(hybrid),
            bfloat16
        );
        EducationalExecution native = InitializedTraining(
            model,
            Execution(bfloat16),
            EducationalExecutionTestContext.Optimizer(hybrid)
        );
        _ = native.TrainStep(Workload(crossEntropy), Input(), Target(crossEntropy), "warmup");
        EducationalTrainingState owner = Owner(native);
        EducationalTrainingSnapshot before = owner.Snapshot;
        float[][] retainedValues = NeuronResetOperationAssertions.ParameterSnapshot(before.Parameters);
        EducationalTrainingState reference = ReferenceState(configuration, before);
        NeuronResetMaterialProvider provider = new(
            configuration,
            before.InitializationRecord,
            StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
        );
        string? policy = crossEntropy ? NeuronResetOperationTestData.PolicyIdentity : null;
        EducationalExecutionSnapshot? retainedReset = null;

        // When: A non-friend caller resets the same neuron twice using the existing production PRNG route.
        for (int generation = 1; generation <= 2; generation++)
        {
            EducationalExecutionBackwardResult gradients = Gradients(native, crossEntropy);
            EducationalExecutionForwardResult cache = native.Forward(
                Workload(crossEntropy),
                Input(),
                "retained",
                Target(crossEntropy),
                retainActivationCache: true
            );
            EducationalExecutionSnapshot actual = EducationalExecutionPublicConsumer.ResetOne(
                native,
                NeuronResetOperationTestData.ActionIdentity,
                policy
            );
            EducationalTrainingSnapshot expected = reference.ResetNeurons(
                [new NeuronCoordinate(0, 1)],
                NeuronResetOperationTestData.ActionIdentity,
                policy,
                provider
            );

            // Then: Parameters, all moment representations, ledger/event bytes and subsequent compute agree exactly.
            EducationalResetAssertions.AssertSnapshot(expected, owner.Snapshot);
            Assert.Equal(expected.Parameters.ParameterGenerationId, actual.ParameterGenerationId);
            Assert.Equal(1UL, actual.UpdateCount);
            Assert.Equal(
                generation,
                Assert.Single(owner.Snapshot.GenerationLedger.NeuronResetGenerationEntries).NeuronResetGeneration
            );
            RequireStaleAuthority(native, gradients, cache, crossEntropy);
            AssertSamePrediction(model, bfloat16, actual, native);
            retainedReset = actual;
        }

        float[] resetValues = retainedReset!
            .Parameters["blocks.00000000.up_projection.weight"]
            .GetReadOnlyStorage<float>()
            .ToArray();
        _ = native.TrainStep(Workload(crossEntropy), Input(), Target(crossEntropy), "after-reset");
        Assert.Equal(2UL, native.Snapshot.UpdateCount);
        Assert.Equal(1UL, retainedReset.UpdateCount);
        Assert.Equal(
            resetValues,
            retainedReset.Parameters["blocks.00000000.up_projection.weight"].GetReadOnlyStorage<float>().ToArray()
        );
        NeuronResetOperationAssertions.AssertParameterSnapshot(before.Parameters, retainedValues);
        Assert.Empty(before.GenerationLedger.NeuronResetGenerationEntries);
    }

    /// <summary>Native reset requires real training state and nonnull required arguments.</summary>
    [Fact]
    public void ShouldRefuseWithoutMutationWhenResetHasNoTrainingStateOrRequiredArguments()
    {
        // Given: A graph-only owner and a separate training owner.
        EducationalExecution graph = InitializedGraph(Model(), Execution(false));
        EducationalExecution native = Training();
        EducationalTrainingSnapshot before = Owner(native).Snapshot;

        // When: Reset is requested without an optimizer or with a missing required argument.
        Assert.Throws<InvalidOperationException>(() =>
            graph.ResetNeurons([new NeuronCoordinate(0, 1)], NeuronResetOperationTestData.ActionIdentity)
        );
        Assert.Throws<ArgumentNullException>(() =>
            native.ResetNeurons(null!, NeuronResetOperationTestData.ActionIdentity)
        );
        Assert.Throws<ArgumentNullException>(() => native.ResetNeurons([new NeuronCoordinate(0, 1)], null!));

        // Then: Neither owner changes and graph-only prediction remains available.
        Assert.Same(before, Owner(native).Snapshot);
        Assert.Null(graph.Snapshot.UpdateCount);
        Assert.NotNull(graph.Predict(PredictionWorkload(), Input(), "after-refusal"));
    }

    /// <summary>Caller-owned coordinate access cannot replace a successfully completed nested update.</summary>
    [Theory]
    [InlineData("train", Label = "nested-training-step")]
    [InlineData("apply", Label = "nested-optimizer-apply")]
    [InlineData("reset", Label = "nested-neuron-reset")]
    [InlineData("load", Label = "nested-checkpoint-load")]
    public void ShouldPreserveStateAndAuthorityWhenResetCoordinatesAttemptNestedMutation(string mutation)
    {
        // Given: Current gradients and a live cache before a caller-owned coordinate list is captured.
        EducationalExecution native = Training(bfloat16: true);
        EducationalTrainingSnapshot before = Owner(native).Snapshot;
        EducationalExecutionBackwardResult gradients = native.Backward(
            Workload(false),
            native.Forward(Workload(false), Input(), "gradients", Target(false), retainActivationCache: true),
            Target(false),
            "gradients"
        );
        EducationalExecutionForwardResult cache = native.Forward(
            Workload(false),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );
        using EducationalExecutionCheckpoint checkpoint = native.DumpState();
        ulong? nestedUpdateCount = null;
        ResetCallbackCoordinates coordinates = new(() =>
            nestedUpdateCount = mutation switch
            {
                "train" => native.TrainStep(Workload(false), Input(), Target(false), "nested").Snapshot.UpdateCount,
                "apply" => native.ApplyOptimizer(gradients).UpdateCount,
                "load" => native.LoadState(checkpoint).UpdateCount,
                _ => native
                    .ResetNeurons([new NeuronCoordinate(0, 1)], NeuronResetOperationTestData.ActionIdentity)
                    .UpdateCount,
            }
        );

        // When: The list indexer attempts mutation while the outer reset is preparing its candidate.
        Exception? error = Record.Exception(() =>
            native.ResetNeurons(coordinates, NeuronResetOperationTestData.ActionIdentity)
        );

        // Then: Reentry refuses before adoption, leaving both earlier authorities usable and releasing the guard.
        Assert.True(
            nestedUpdateCount is null,
            $"Reset silently replaced nested completed update {nestedUpdateCount} with update {native.Snapshot.UpdateCount}."
        );
        Assert.IsType<OptimizerException>(error);
        Assert.Same(before, Owner(native).Snapshot);
        Assert.NotNull(native.Backward(Workload(false), cache, Target(false), "retained"));
        Assert.Equal(1UL, native.ApplyOptimizer(gradients).UpdateCount);
        Assert.Equal(
            1UL,
            native.ResetNeurons([new NeuronCoordinate(0, 1)], NeuronResetOperationTestData.ActionIdentity).UpdateCount
        );
        Assert.Equal(
            1,
            Assert.Single(Owner(native).Snapshot.GenerationLedger.NeuronResetGenerationEntries).NeuronResetGeneration
        );
    }

    internal static EducationalTrainingState Owner(EducationalExecution native)
    {
        return (EducationalTrainingState)
            typeof(EducationalExecution)
                .GetField("training", BindingFlags.Instance | BindingFlags.NonPublic)!
                .GetValue(native)!;
    }

    /// <summary>
    /// An independent training owner over the same snapshot, reset through the existing internal path.
    /// </summary>
    private static EducationalTrainingState ReferenceState(
        AdmittedConfiguration configuration,
        EducationalTrainingSnapshot before
    )
    {
        return new(
            configuration,
            before.Parameters,
            before.OptimizerState,
            before.GenerationLedger,
            before.InitializationRecord
        );
    }

    /// <summary>
    /// One backward over a fresh retained forward, so the gradients belong to the current generation.
    /// </summary>
    private static EducationalExecutionBackwardResult Gradients(EducationalExecution native, bool crossEntropy)
    {
        return native.Backward(
            Workload(crossEntropy),
            native.Forward(
                Workload(crossEntropy),
                Input(),
                "gradients",
                Target(crossEntropy),
                retainActivationCache: true
            ),
            Target(crossEntropy),
            "gradients"
        );
    }

    /// <summary>After a reset, gradients and retained caches of the earlier generation are refused.</summary>
    private static void RequireStaleAuthority(
        EducationalExecution native,
        EducationalExecutionBackwardResult gradients,
        EducationalExecutionForwardResult cache,
        bool crossEntropy
    )
    {
        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(gradients));
        Assert.Equal(
            OperatorException.StaleOrMissingCache,
            Assert
                .Throws<OperatorException>(() =>
                    native.Backward(Workload(crossEntropy), cache, Target(crossEntropy), "retained")
                )
                .Code
        );
    }

    /// <summary>A graph rebuilt from the reset snapshot predicts the same bits as the reset owner.</summary>
    private static void AssertSamePrediction(
        ModelConfiguration model,
        bool bfloat16,
        EducationalExecutionSnapshot actual,
        EducationalExecution native
    )
    {
        EducationalExecution rebuilt = EducationalExecution.CreateGraph(model, Execution(bfloat16), actual.Parameters);
        TensorBitAssertions.Equal(
            rebuilt.Predict(PredictionWorkload(), Input(), "prediction"),
            native.Predict(PredictionWorkload(), Input(), "prediction")
        );
    }

    private sealed class ResetCallbackCoordinates(Action callback) : IReadOnlyList<NeuronCoordinate>
    {
        public int Count => 1;

        public NeuronCoordinate this[int index]
        {
            get
            {
                ArgumentOutOfRangeException.ThrowIfNotEqual(index, 0);
                callback();
                return new NeuronCoordinate(0, 1);
            }
        }

        public IEnumerator<NeuronCoordinate> GetEnumerator()
        {
            yield return this[0];
        }

        IEnumerator IEnumerable.GetEnumerator()
        {
            return GetEnumerator();
        }
    }
}

/// <summary>Refusal admission checks for educational native neuron reset.</summary>
public sealed class EducationalExecutionResetAdmissionTests : ExecutionResetAdmissionSuite
{
    internal override string ValidActionIdentity => NeuronResetOperationTestData.ActionIdentity;

    internal override ResetAdmissionFixture CreateResetAdmissionFixture()
    {
        EducationalExecution native = Training(bfloat16: true);
        EducationalTrainingState owner = EducationalExecutionResetTests.Owner(native);
        EducationalTrainingSnapshot before = owner.Snapshot;
        WorkloadConfiguration workload = Workload(false);
        EducationalExecutionBackwardResult gradients = native.Backward(
            workload,
            native.Forward(workload, Input(), "gradients", Target(false), retainActivationCache: true),
            Target(false),
            "gradients"
        );
        EducationalExecutionForwardResult cache = native.Forward(
            workload,
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );
        return new ResetAdmissionFixture(
            (coordinates, action, policy) => _ = native.ResetNeurons(coordinates, action, policy),
            () =>
            {
                Assert.Same(before, owner.Snapshot);
                Assert.NotNull(native.Backward(workload, cache, Target(false), "retained"));
                Assert.Equal(1UL, native.ApplyOptimizer(gradients).UpdateCount);
            }
        );
    }
}
