using System;
using System.Linq;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.OptimizerSupport;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using static Kamerton.Optimized.Tests.TrainingState.OptimizedTrainingStateFixture;
using OptimizedGraphBackwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphBackwardResult<float>;
using OptimizedGraphForwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphForwardResult<float>;
using OptimizedTrainingSnapshot = Kamerton.Optimized.Runner.Training.OptimizedTrainingSnapshot<float>;
using OptimizedTrainingState = Kamerton.Optimized.Runner.Training.OptimizedTrainingState<float>;
using OptimizedTrainingStepResult = Kamerton.Optimized.Runner.Training.OptimizedTrainingStepResult<float>;

namespace Kamerton.Optimized.Tests.TrainingState;

/// <summary>Real engine/optimizer composition, generation ownership, and failure-atomic adoption.</summary>
public sealed class OptimizedTrainingStateTests
{
    /// <summary>Verifies full training still consumes the existing independently pinned graph answers.</summary>
    /// <param name="crossEntropy">Whether the graph uses class-index cross-entropy targets.</param>
    /// <param name="outputBias">Whether the output projection includes its bias.</param>
    [Theory]
    [InlineData(false, false, Label = "mse-bias-free")]
    [InlineData(false, true, Label = "mse-biased")]
    [InlineData(true, false, Label = "cross-entropy-bias-free")]
    [InlineData(true, true, Label = "cross-entropy-biased")]
    public void ShouldPreserveGraphKnownAnswersWhenTrainingCompositionRuns(bool crossEntropy, bool outputBias)
    {
        // Given: Existing independent two-block graph words, unchanged by the new runner composition.
        OptimizedGraphKnownAnswer expected = crossEntropy
            ? outputBias
                ? OptimizedGraphKnownAnswerData.CrossEntropyBiased
                : OptimizedGraphKnownAnswerData.CrossEntropyBiasFree
            : outputBias
                ? OptimizedGraphKnownAnswerData.MeanSquaredErrorBiased
                : OptimizedGraphKnownAnswerData.MeanSquaredErrorBiasFree;
        ConfigurationRecord graph = CreateConfiguration(
            expected.LossIdentity,
            outputBias,
            batchSize: 2,
            rmsEpsilon: 0.25,
            blockCount: 2,
            intermediateWidth: 2
        );
        ConfigurationRecord configuration = CreateTrainingConfiguration(
            graph.ModelConfiguration,
            OptimizerFacadeTestContext.Optimizer(),
            graph.WorkloadConfiguration
        );
        OptimizedParameterRegistry parameters = OptimizedGraphTestContext
            .CreateGraphEngine(configuration, OptimizedGraphKnownAnswerData.ParameterValues)
            .Parameters;
        OptimizerState state = OptimizerStateFactory.Create(
            configuration.OptimizerConfiguration!,
            ParameterShapePlan.Create(configuration.ModelConfiguration),
            new OptimizerParameterSourceAdapter(parameters)
        );
        OptimizedTrainingState training = OptimizedExecutionTestContext.State<float>(configuration, parameters, state);
        TensorViewBinding target = crossEntropy
            ? ContiguousClassIndex(OptimizedGraphKnownAnswerData.ClassIndexTarget, [2])
            : ContiguousView(OptimizedGraphKnownAnswerData.MeanSquaredErrorTarget, [2, 2]);

        // When: The real runner executes forward, backward, and optimizer without replacing any phase.
        OptimizedTrainingStepResult result = training.TrainStep(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            ContiguousView(OptimizedGraphKnownAnswerData.Input, [2, 2]),
            target,
            "known_answer",
            Active(configuration)
        );

        // Then: Every pinned graph word survives composition and optimizer state advances once.
        Assert.Equal(expected.Output, result.Forward.Output.Values.ToArray());
        Assert.Equal(expected.Loss, result.Backward.Loss.Values[0]);
        Assert.Equal(expected.InputGradient, result.Backward.InputGradient.Values.ToArray());
        foreach (OptimizedGraphExpectedGradient gradient in expected.Gradients)
        {
            Assert.Equal(gradient.Values, result.Backward.Gradients.Get(gradient.Name).Values.ToArray());
        }

        Assert.Equal(1UL, result.Snapshot.OptimizerState.CohortAges.UpdateCount);
    }

    /// <summary>Verifies partial, repeated, malformed and nonfinite writes never escape into a registry.</summary>
    [Fact]
    public void ShouldRejectInvalidWritesWhenParameterReplacementIsPrivate()
    {
        // Given: A fresh replacement builder and immutable all-one source generation.
        OptimizedParameterRegistry source = CreateState(
            Configuration(hybrid: false),
            allOnes: true
        ).Snapshot.Parameters;
        using OptimizedParameterUpdate update = new(source);

        // When: Incomplete completion and invalid writes are attempted before valid sequential blocks.
        Assert.Throws<ArgumentException>(() => update.Complete());
        Assert.Throws<ArgumentException>(() => update.Write(1, 0, [1.0F]));
        Assert.Throws<ArgumentException>(() => update.Write(0, ulong.MaxValue, [1.0F]));
        Assert.Throws<ArgumentException>(() => update.Write(0, 0, []));
        Assert.Throws<ArgumentException>(() => update.Write(0, 0, new float[100]));
        Assert.Throws<KernelException>(() => update.Write(0, 0, [float.NaN]));
        for (int index = 0; index < source.Count; index++)
        {
            float[] values = Values(source, index);
            update.Write(index, 0, values.AsSpan(0, 1));
            if (values.Length > 1)
            {
                update.Write(index, 1, values.AsSpan(1));
            }
        }

        Assert.Throws<ArgumentException>(() => update.Complete(source.ParameterGenerationId));
        OptimizedParameterRegistry completed = update.Complete();

        // Then: Only a complete fresh generation is returned; all subsequent writes/completions refuse.
        Assert.NotSame(source, completed);
        Assert.NotEqual(source.ParameterGenerationId, completed.ParameterGenerationId);
        Assert.Equal(source.Fingerprint, completed.Fingerprint);
        Assert.Throws<ArgumentException>(() => update.Complete());
        Assert.Throws<ArgumentException>(() => update.Write(0, 0, [2.0F]));
        Assert.Equal(1.0F, Values(source, 0)[0]);
        Assert.Equal(1.0F, Values(completed, 0)[0]);
    }

    /// <summary>Verifies the pinned optimizer word through real immutable engine parameters.</summary>
    [Fact]
    public void ShouldMatchAdamKnownAnswerWhenRealParameterRegistryIsUpdated()
    {
        // Given: Real all-one engine parameters and one independently specified nonzero gradient.
        ConfigurationRecord configuration = Configuration(hybrid: false);
        OptimizedTrainingState training = CreateState(configuration, allOnes: true);
        OptimizedTrainingSnapshot before = training.Snapshot;
        OptimizedGradientRegistry gradients = Gradients(before.Parameters);
        OptimizedGraphForwardResult cached = before.Engine.Forward(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            ContiguousView([1.0F, 2.0F], [1, 2]),
            "old_cache"
        );

        // When: The optimizer writes a complete replacement through the engine-owned builder.
        OptimizedTrainingSnapshot after = training.ApplyOptimizer(gradients, Active(configuration));

        // Then: The exact KAT advances atomically, with fresh storage and stale old reverse authority.
        Assert.Equal(0x3F7D2F1BU, BitConverter.SingleToUInt32Bits(Values(after.Parameters, 0)[0]));
        Assert.Equal(1.0F, Values(before.Parameters, 0)[0]);
        Assert.NotSame(before, after);
        Assert.Same(after, training.Snapshot);
        Assert.Equal(1UL, after.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(0UL, before.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(after.Parameters.ParameterGenerationId.Value, after.OptimizerState.ParameterGenerationId.Value);
        for (int index = 0; index < before.Parameters.Count; index++)
        {
            Assert.NotEqual(
                before.Parameters[index].Tensor.BindDirectBinary32("old").StorageIdentity,
                after.Parameters[index].Tensor.BindDirectBinary32("new").StorageIdentity
            );
        }

        Assert.Throws<KernelException>(() =>
            before.Engine.Backward(
                configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
                cached.ActivationCache,
                ContiguousView([0.0F, 0.0F], [1, 2]),
                "old_cache"
            )
        );
    }

    /// <summary>Verifies real multi-step graph composition across both admitted optimizer variants.</summary>
    /// <param name="hybrid">Whether the model has a genuinely quantized matrix state.</param>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "hybrid-q8-mixed-state")]
    public void ShouldAdvanceCoherentGenerationsWhenTwoTrainingStepsRun(bool hybrid)
    {
        // Given: An admitted graph and an input whose large variant crosses the actual q8 threshold.
        ConfigurationRecord configuration = Configuration(hybrid);
        OptimizedTrainingState training = CreateState(configuration);
        OptimizedTrainingSnapshot initial = training.Snapshot;
        int inputWidth = configuration.ModelConfiguration.InputWidth;
        float[] inputs = new float[inputWidth];
        inputs[0] = 1.0F;
        inputs[1] = 2.0F;
        TensorViewBinding input = ContiguousView(inputs, [1, (ulong)inputWidth]);
        TensorViewBinding target = ContiguousView([0.25F, -0.5F], [1, 2]);

        // When: Two full forward/backward/update compositions consume their own current generations.
        OptimizedTrainingStepResult first = training.TrainStep(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            input,
            target,
            "step_one",
            Active(configuration)
        );
        OptimizedTrainingStepResult second = training.TrainStep(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            input,
            target,
            "step_two",
            Active(configuration)
        );

        // Then: Both graph receipts bind their true starting generation and state advances twice.
        Assert.Equal(initial.Parameters.ParameterGenerationId, first.Backward.Gradients.SourceParameterGenerationId);
        Assert.Equal(
            first.Snapshot.Parameters.ParameterGenerationId,
            second.Backward.Gradients.SourceParameterGenerationId
        );
        Assert.Equal(2UL, second.Snapshot.OptimizerState.CohortAges.UpdateCount);
        Assert.Same(second.Snapshot, training.Snapshot);
        Assert.Equal(
            initial.OptimizerState.ParameterGenerationId.Value,
            initial.Parameters.ParameterGenerationId.Value
        );
        Assert.Equal(0UL, initial.OptimizerState.CohortAges.UpdateCount);
        Assert.True(float.IsFinite(first.Backward.Loss.Values[0]));
        Assert.True(float.IsFinite(second.Backward.Loss.Values[0]));
        Assert.NotEqual(initial.Parameters.ParameterGenerationId, second.Snapshot.Parameters.ParameterGenerationId);
        if (hybrid)
        {
            BlockwiseQ8MomentStorage moment = Assert.IsType<BlockwiseQ8MomentStorage>(
                second.Snapshot.OptimizerState.Payload[0].FirstMoment
            );
            Assert.Contains(moment.Codes.ToArray(), code => code != OptimizerQ8Codebooks.SignedZeroCode);
            Assert.IsType<Binary32MomentStorage>(second.Snapshot.OptimizerState.Payload[1].FirstMoment);
        }
    }

    /// <summary>Verifies a stale gradient refuses without replacing current state or invalidating its cache.</summary>
    [Fact]
    public void ShouldPreserveStateAndCacheWhenOldGradientsAreReplayed()
    {
        // Given: Gradients retained across one successful adoption and a fresh current cache.
        ConfigurationRecord configuration = Configuration(hybrid: false);
        OptimizedTrainingState training = CreateState(configuration, allOnes: true);
        OptimizedGradientRegistry oldGradients = Gradients(training.Snapshot.Parameters);
        OptimizedTrainingSnapshot current = training.ApplyOptimizer(oldGradients, Active(configuration));
        TensorViewBinding target = ContiguousView([0.0F, 0.0F], [1, 2]);
        OptimizedGraphForwardResult forward = current.Engine.Forward(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            ContiguousView([1.0F, 2.0F], [1, 2]),
            "current_cache"
        );

        // When: A stale generation attempts another optimizer apply.
        Assert.Throws<OptimizerException>(() => training.ApplyOptimizer(oldGradients, Active(configuration)));

        // Then: No adoption occurred and the untouched current cache still performs backward.
        Assert.Same(current, training.Snapshot);
        OptimizedGraphBackwardResult backward = current.Engine.Backward(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            forward.ActivationCache,
            target,
            "current_cache"
        );
        Assert.Equal(current.Parameters.ParameterGenerationId, backward.Gradients.SourceParameterGenerationId);
    }

    /// <summary>Verifies failed graph execution cannot consume a previously exposed cache.</summary>
    [Fact]
    public void ShouldPreservePreviousCacheWhenTrainingTargetIsMalformed()
    {
        // Given: A live snapshot with an existing valid forward cache.
        ConfigurationRecord configuration = Configuration(hybrid: false);
        OptimizedTrainingState training = CreateState(configuration);
        OptimizedTrainingSnapshot before = training.Snapshot;
        TensorViewBinding input = ContiguousView([1.0F, 2.0F], [1, 2]);
        OptimizedGraphForwardResult forward = before.Engine.Forward(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            input,
            "kept_cache"
        );

        // When: A private training attempt reaches a malformed target shape.
        Assert.Throws<KernelException>(() =>
            training.TrainStep(
                configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
                input,
                ContiguousView([0.0F], [1, 1]),
                "bad_step",
                Active(configuration)
            )
        );

        // Then: The old parameters/state/cache remain valid and no update count advances.
        Assert.Same(before, training.Snapshot);
        Assert.Equal(0UL, before.OptimizerState.CohortAges.UpdateCount);
        Assert.NotNull(
            before.Engine.Backward(
                configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
                forward.ActivationCache,
                ContiguousView([0.0F, 0.0F], [1, 2]),
                "kept_cache"
            )
        );
    }

    /// <summary>Verifies frozen cohorts keep exact parameter and moment words through the real adapter.</summary>
    [Fact]
    public void ShouldRetainFrozenWordsWhenAllCohortsAreHeld()
    {
        // Given: A complete frozen-cohort selection over nonzero graph parameters and gradients.
        ConfigurationRecord configuration = Configuration(hybrid: true);
        OptimizedTrainingState training = CreateState(configuration, allOnes: true);
        OptimizedTrainingSnapshot before = training.Snapshot;
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(
            ParameterShapePlan.Create(configuration.ModelConfiguration)
        );
        string[] ordinals =
        [
            .. Enumerable
                .Range(0, checked((int)layout.CohortCount))
                .Select(value => value.ToString(System.Globalization.CultureInfo.InvariantCulture)),
        ];

        // When: The ordinary optimizer path applies with every cohort frozen.
        OptimizedTrainingSnapshot after = training.ApplyOptimizer(
            Gradients(before.Parameters),
            FreezeSelection.Create(layout, ordinals)
        );

        // Then: Numerical values and products are preserved even though the snapshot is newly owned.
        Assert.NotSame(before, after);
        Assert.NotEqual(before.Parameters.ParameterGenerationId, after.Parameters.ParameterGenerationId);
        Assert.Equal(before.Parameters.Fingerprint, after.Parameters.Fingerprint);
        Assert.Equal(
            before.OptimizerState.CohortAges.FirstBetaProduct.ToArray(),
            after.OptimizerState.CohortAges.FirstBetaProduct.ToArray()
        );
        for (int index = 0; index < before.Parameters.Count; index++)
        {
            Assert.Equal(Values(before.Parameters, index), Values(after.Parameters, index));
        }

        BlockwiseQ8MomentStorage oldMoment = Assert.IsType<BlockwiseQ8MomentStorage>(
            before.OptimizerState.Payload[0].FirstMoment
        );
        BlockwiseQ8MomentStorage newMoment = Assert.IsType<BlockwiseQ8MomentStorage>(
            after.OptimizerState.Payload[0].FirstMoment
        );
        Assert.Equal(oldMoment.Codes.ToArray(), newMoment.Codes.ToArray());
        Assert.Equal(oldMoment.Scales.ToArray(), newMoment.Scales.ToArray());
    }

    private static ConfigurationRecord Configuration(bool hybrid)
    {
        return CreateTrainingConfiguration(
            hybrid ? OptimizerFacadeTestContext.HybridModel() : OptimizerFacadeTestContext.Model(),
            hybrid ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer()
        );
    }
}
