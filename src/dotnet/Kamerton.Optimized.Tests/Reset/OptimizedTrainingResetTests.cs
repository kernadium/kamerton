using System;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.Optimized.Tests.Optimizer;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using static Kamerton.Optimized.Tests.Reset.OptimizedTrainingResetFixture;
using OptimizedGraphForwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphForwardResult<float>;
using OptimizedTrainingSnapshot = Kamerton.Optimized.Runner.Training.OptimizedTrainingSnapshot<float>;
using OptimizedTrainingState = Kamerton.Optimized.Runner.Training.OptimizedTrainingState<float>;
using OptimizedTrainingStepResult = Kamerton.Optimized.Runner.Training.OptimizedTrainingStepResult<float>;

namespace Kamerton.Optimized.Tests.Reset;

/// <summary>Real reset adoption binds parameters, optimizer state, ledger, event and live cache.</summary>
public sealed class OptimizedTrainingResetTests
{
    /// <summary>Verifies real deterministic reset material participates in both optimizer training paths.</summary>
    [Theory]
    [InlineData(false, Label = "production-adamw32")]
    [InlineData(true, Label = "production-hybrid-q8")]
    public void ShouldContinueTrainingWhenProductionProviderResetsParameters(bool hybrid)
    {
        // Given: Nonzero moments from a real graph step and its current cache.
        ConfigurationRecord configuration = Configuration(hybrid);
        OptimizedTrainingState training = CreateState(configuration);
        _ = training.TrainStep(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            Input(),
            Target(),
            "before_production_reset",
            Active(configuration)
        );
        OptimizedTrainingSnapshot before = training.Snapshot;
        OptimizedGraphForwardResult cache = before.Engine.Forward(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            Input(),
            "old_cache"
        );

        // When: Runner chooses its production PRNG provider without a test material source.
        NeuronResetCandidate reset = training.Reset(Request(configuration, before));
        OptimizedTrainingSnapshot after = training.Snapshot;

        // Then: One complete generation/ledger is adopted and the next training step consumes it.
        Assert.NotEqual(before.Parameters.ParameterGenerationId, after.Parameters.ParameterGenerationId);
        Assert.Same(reset.ResetEvent, after.LastResetEvent);
        Assert.Equal(1, after.GenerationLedger.GetGenerationOrZero(new NeuronCoordinate(0, 0)));
        Assert.Equal(before.OptimizerState.CohortAges.UpdateCount, after.OptimizerState.CohortAges.UpdateCount);
        Assert.Throws<KernelException>(() =>
            before.Engine.Backward(
                configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
                cache.ActivationCache,
                Target(),
                "old_cache"
            )
        );
        Assert.Equal(
            2UL,
            training
                .TrainStep(
                    configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
                    Input(),
                    Target(),
                    "after_production_reset",
                    Active(configuration)
                )
                .Snapshot.OptimizerState.CohortAges.UpdateCount
        );
    }

    /// <summary>Verifies coherent train/reset/train state with genuinely quantized block matrices.</summary>
    /// <param name="hybrid">Whether reset must preserve and update q8 moment blocks.</param>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "hybrid-q8-4096-element-projections")]
    public void ShouldAdoptCompleteResetWhenTrainingStateOwnsEveryGeneration(bool hybrid)
    {
        // Given: A completed real graph step and a fresh live cache over nonzero moment state.
        ConfigurationRecord configuration = Configuration(hybrid);
        OptimizedTrainingState training = CreateState(configuration);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        _ = training.TrainStep(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            Input(),
            Target(),
            "before_reset",
            Active(configuration)
        );
        OptimizedTrainingSnapshot before = training.Snapshot;
        OptimizedGraphForwardResult cached = before.Engine.Forward(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            Input(),
            "stale_after_reset"
        );
        OptimizerTestResetProvider provider = new(plan);
        NeuronResetRequest request = Request(configuration, before);

        // When: Runner composes its own engine and optimizer ports, then adopts one complete reset.
        NeuronResetCandidate candidate = training.Reset(request, provider);
        OptimizedTrainingSnapshot after = training.Snapshot;

        // Then: Metadata and numeric state advance together, without a training-age increment.
        Assert.NotSame(before, after);
        Assert.Same(candidate.OptimizerState, after.OptimizerState);
        Assert.Same(candidate.GenerationLedger, after.GenerationLedger);
        Assert.Same(candidate.ResetEvent, after.LastResetEvent);
        Assert.Equal(1UL, after.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(0, before.GenerationLedger.GetGenerationOrZero(new NeuronCoordinate(0, 0)));
        Assert.Equal(1, after.GenerationLedger.GetGenerationOrZero(new NeuronCoordinate(0, 0)));
        Assert.Equal(before.Parameters.ParameterGenerationId.Value, candidate.ResetEvent.PreParameterGenerationId);
        Assert.Equal(after.Parameters.ParameterGenerationId.Value, candidate.ResetEvent.PostParameterGenerationId);
        Assert.Equal(candidate.EventSha256, NeuronResetEventCodec.Hash(candidate.EventPayload));
        Assert.Equal(
            candidate.GenerationLedgerSha256,
            NeuronResetGenerationLedgerCodec.Hash(candidate.GenerationLedgerPayload)
        );
        AssertResetValues(plan, before, after, hybrid);
        Assert.Throws<KernelException>(() =>
            before.Engine.Backward(
                configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
                cached.ActivationCache,
                Target(),
                "stale_after_reset"
            )
        );
        OptimizedTrainingStepResult next = training.TrainStep(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            Input(),
            Target(),
            "after_reset",
            Active(configuration)
        );
        Assert.Equal(2UL, next.Snapshot.OptimizerState.CohortAges.UpdateCount);
        Assert.Same(after.GenerationLedger, next.Snapshot.GenerationLedger);
        Assert.Same(after.LastResetEvent, next.Snapshot.LastResetEvent);
    }

    /// <summary>Verifies exact-content equality cannot authenticate an obsolete state owner.</summary>
    [Fact]
    public void ShouldRefuseOldResetWhenFrozenUpdatePreservesParameterDigest()
    {
        // Given: A reset request retained across an all-frozen update with unchanged parameter words.
        ConfigurationRecord configuration = Configuration(hybrid: false);
        OptimizedTrainingState training = CreateState(configuration);
        OptimizedTrainingSnapshot before = training.Snapshot;
        NeuronResetRequest request = Request(configuration, before);
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(
            ParameterShapePlan.Create(configuration.ModelConfiguration)
        );
        string[] frozen =
        [
            .. Enumerable
                .Range(0, checked((int)layout.CohortCount))
                .Select(value => value.ToString(System.Globalization.CultureInfo.InvariantCulture)),
        ];
        _ = training.ApplyOptimizer(Gradients(before.Parameters), FreezeSelection.Create(layout, frozen));
        OptimizedTrainingSnapshot current = training.Snapshot;
        OptimizerUnexpectedResetProvider provider = new();

        // When: The old request's still-equal content digest attempts to authorize another mutation.
        Assert.Throws<OptimizerException>(() => training.Reset(request, provider));

        // Then: Snapshot ownership rejects before material computation, without changing current state.
        Assert.NotEqual(before.Parameters.ParameterGenerationId, current.Parameters.ParameterGenerationId);
        Assert.Equal(before.Parameters.Fingerprint, current.Parameters.Fingerprint);
        Assert.Same(current, training.Snapshot);
        Assert.Equal(0, provider.CallCount);
    }

    /// <summary>Verifies a used reset request cannot advance the same ledger twice.</summary>
    [Fact]
    public void ShouldRefuseReplayWhenResetWasAlreadyAdopted()
    {
        // Given: A successfully adopted reset and its retained prior request.
        ConfigurationRecord configuration = Configuration(hybrid: false);
        OptimizedTrainingState training = CreateState(configuration);
        NeuronResetRequest request = Request(configuration, training.Snapshot);
        _ = training.Reset(
            request,
            new OptimizerTestResetProvider(ParameterShapePlan.Create(configuration.ModelConfiguration))
        );
        OptimizedTrainingSnapshot current = training.Snapshot;
        OptimizerUnexpectedResetProvider provider = new();

        // When: The same action is replayed against the already advanced state.
        Assert.Throws<OptimizerException>(() => training.Reset(request, provider));

        // Then: Neither a second ledger generation nor another material computation occurs.
        Assert.Same(current, training.Snapshot);
        Assert.Equal(1, current.GenerationLedger.GetGenerationOrZero(new NeuronCoordinate(0, 0)));
        Assert.Equal(0, provider.CallCount);
    }

    /// <summary>Verifies individually well-formed but foreign authorities cannot reset current state.</summary>
    /// <param name="mutation">Which external authority differs from the runner's current state.</param>
    [Theory]
    [InlineData("seed", Label = "foreign-seed")]
    [InlineData("ledger", Label = "foreign-initialization-ledger")]
    [InlineData("configuration", Label = "foreign-configuration-digest")]
    public void ShouldPreserveCacheWhenResetAuthorityIsForeign(string mutation)
    {
        // Given: Current parameters and a valid cache with one foreign but well-formed authority.
        ConfigurationRecord configuration = Configuration(hybrid: false);
        OptimizedTrainingState training = CreateState(configuration);
        OptimizedTrainingSnapshot before = training.Snapshot;
        OptimizedGraphForwardResult cached = before.Engine.Forward(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            Input(),
            "kept_cache"
        );
        NeuronResetRequest request = Request(configuration, before, mutation);
        OptimizerUnexpectedResetProvider provider = new();

        // When: Admission compares the request against the actual training identity and ledger.
        Assert.Throws<OptimizerException>(() => training.Reset(request, provider));

        // Then: The refusal precedes any material request or mutation and the live cache survives.
        Assert.Equal(0, provider.CallCount);
        Assert.Same(before, training.Snapshot);
        Assert.NotNull(
            before.Engine.Backward(
                configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
                cached.ActivationCache,
                Target(),
                "kept_cache"
            )
        );
    }

    /// <summary>Verifies provider failure, including mutation reentry, cannot partially adopt state.</summary>
    /// <param name="reenter">Whether the provider attempts a nested optimizer mutation.</param>
    /// <param name="load">Whether the provider attempts a nested native checkpoint load.</param>
    [Theory]
    [InlineData(false, false, Label = "material-provider-failure")]
    [InlineData(true, false, Label = "material-provider-reentrant-mutation")]
    [InlineData(false, true, Label = "material-provider-reentrant-load")]
    public void ShouldPreserveStateWhenResetMaterialProviderFails(bool reenter, bool load)
    {
        // Given: A live cache and an external provider that either fails or tries nested mutation.
        ConfigurationRecord configuration = Configuration(hybrid: false);
        OptimizedTrainingState training = CreateState(configuration);
        OptimizedTrainingSnapshot before = training.Snapshot;
        OptimizedGraphForwardResult cached = before.Engine.Forward(
            configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
            Input(),
            "kept_cache"
        );
        using OptimizedExecutionCheckpoint checkpoint = training.DumpCheckpoint();
        ResetCallbackProvider provider = new(() =>
        {
            if (load)
            {
                _ = training.LoadCheckpoint(checkpoint);
            }

            if (reenter)
            {
                _ = training.ApplyOptimizer(Gradients(before.Parameters), Active(configuration));
            }

            throw new OptimizerException("Deliberate material failure before reset adoption.");
        });

        // When: The material call fails before a complete candidate is available.
        Assert.Throws<OptimizerException>(() => training.Reset(Request(configuration, before), provider));

        // Then: All state and cache remain usable, and cleanup permits a later ordinary step.
        Assert.Same(before, training.Snapshot);
        Assert.Null(before.LastResetEvent);
        Assert.Empty(before.GenerationLedger.NeuronResetGenerationEntries);
        Assert.NotNull(
            before.Engine.Backward(
                configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
                cached.ActivationCache,
                Target(),
                "kept_cache"
            )
        );
        Assert.Equal(
            1UL,
            training
                .TrainStep(
                    configuration.WorkloadConfiguration ?? OptimizedKernelTestContext.Workload(),
                    Input(),
                    Target(),
                    "recovered",
                    Active(configuration)
                )
                .Snapshot.OptimizerState.CohortAges.UpdateCount
        );
    }

    private static ConfigurationRecord Configuration(bool hybrid)
    {
        ModelConfiguration model = new(2, 64, 64, 1, 2, false, 1.0E-6);
        return CreateTrainingConfiguration(
            model,
            hybrid ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer()
        );
    }

    private static OptimizedTrainingState CreateState(ConfigurationRecord configuration)
    {
        OptimizedParameterRegistry parameters = OptimizedGraphTestContext
            .CreateGraphEngine(configuration, OptimizedGraphTestContext.ValuesFor)
            .Parameters;
        OptimizerState state = OptimizerStateFactory.Create(
            configuration.OptimizerConfiguration!,
            ParameterShapePlan.Create(configuration.ModelConfiguration),
            new OptimizerParameterSourceAdapter(parameters)
        );
        return OptimizedExecutionTestContext.State<float>(configuration, parameters, state);
    }

    private static FreezeSelection Active(ConfigurationRecord configuration)
    {
        return FreezeSelection.Create(
            OptimizerCohortLayout.Create(ParameterShapePlan.Create(configuration.ModelConfiguration)),
            []
        );
    }

    private static TensorViewBinding Input()
    {
        return ContiguousView([1.0F, 2.0F], [1, 2]);
    }

    private static TensorViewBinding Target()
    {
        return ContiguousView([0.25F, -0.5F], [1, 2]);
    }

    private sealed class ResetCallbackProvider(Action callback) : INeuronResetMaterialProvider
    {
        public NeuronResetMaterialResult Materialize(NeuronResetMaterialRequest request)
        {
            callback();
            throw new InvalidOperationException("The deliberate reset callback must throw.");
        }
    }
}
