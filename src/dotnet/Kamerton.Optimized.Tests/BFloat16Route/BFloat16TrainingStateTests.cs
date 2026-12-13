using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.OptimizerSupport;
using Xunit;
using static Kamerton.Optimized.Tests.BFloat16Route.BFloat16GraphTestContext;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphKnownAnswerData;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphTestContext;

namespace Kamerton.Optimized.Tests.BFloat16Route;

/// <summary>Verifies typed activation execution composes with the existing fp32 optimizer owner.</summary>
public sealed class BFloat16TrainingStateTests
{
    /// <summary>Verifies fresh compute weights are produced from each newly adopted fp32 generation.</summary>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "hybrid_with_actual_q8_matrix")]
    public void ShouldAdvanceTypedGenerationsWhenBFloat16TrainingRuns(bool hybrid)
    {
        // Given: FP32 primary parameters and a BF16 graph, including a genuinely quantized optimizer case.
        ConfigurationRecord configuration = TrainingConfiguration(hybrid);
        OptimizedTrainingState<BFloat16> training = CreateTraining(configuration, hybrid);
        OptimizedTrainingSnapshot<BFloat16> initial = training.Snapshot;
        TensorViewBinding input = TrainingInput(configuration, hybrid);
        TensorViewBinding target = hybrid ? View([0.25F, -0.5F], 1, 2) : View(MeanSquaredErrorTarget, 2, 2);

        // When: Two actual forward/backward/update steps adopt new primary and compute generations.
        OptimizedTrainingStepResult<BFloat16> first = training.TrainStep(
            configuration.WorkloadConfiguration!,
            input,
            target,
            "first",
            Active(configuration)
        );
        OptimizedTrainingStepResult<BFloat16> second = training.TrainStep(
            configuration.WorkloadConfiguration!,
            input,
            target,
            "second",
            Active(configuration)
        );

        // Then: BF16 results and fp32 gradients bind their exact generations; optimizer state advances twice.
        Assert.Equal(initial.Parameters.ParameterGenerationId, first.Backward.Gradients.SourceParameterGenerationId);
        Assert.Equal(
            first.Snapshot.Parameters.ParameterGenerationId,
            second.Backward.Gradients.SourceParameterGenerationId
        );
        Assert.Equal(2UL, second.Snapshot.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(0UL, initial.OptimizerState.CohortAges.UpdateCount);
        Assert.Same(second.Snapshot, training.Snapshot);
        Assert.NotEqual(initial.Parameters.ParameterGenerationId, second.Snapshot.Parameters.ParameterGenerationId);
        foreach (OptimizedParameterEntry parameter in second.Snapshot.Parameters)
        {
            Assert.Equal(ElementDType.Binary32, parameter.Tensor.Descriptor.ElementDType);
        }

        if (hybrid)
        {
            Assert.IsType<BlockwiseQ8MomentStorage>(second.Snapshot.OptimizerState.Payload[0].FirstMoment);
        }
        else
        {
            AssertBits(
                BFloat16GraphKnownAnswerData.Get(configuration.WorkloadConfiguration!.LossIdentity!.Value, true).Output,
                first.Forward.Output
            );
        }
    }

    /// <summary>
    /// Verifies private execution shares immutable compute weights without sharing reverse authority.
    /// </summary>
    [Fact]
    public void ShouldPreserveExposedCacheWhenPrivateTrainingAttemptFails()
    {
        // Given: A current snapshot with a caller-owned forward authority and its retained BF16 weights.
        ConfigurationRecord configuration = TrainingConfiguration(hybrid: false);
        OptimizedTrainingState<BFloat16> training = CreateTraining(configuration, hybrid: false);
        OptimizedTrainingSnapshot<BFloat16> before = training.Snapshot;
        TensorViewBinding input = View(Input, 2, 2);
        OptimizedGraphForwardResult<BFloat16> exposed = before.Engine.Forward(
            configuration.WorkloadConfiguration!,
            input,
            "exposed"
        );
        OptimizedGraphEngine<BFloat16> independent = before.Engine.CreateExecution();
        OptimizedGraphForwardResult<BFloat16> privateForward = independent.Forward(
            configuration.WorkloadConfiguration!,
            input,
            "private"
        );

        // When: A training attempt fails target admission after doing its private forward phase.
        Assert.Throws<KernelException>(() =>
            training.TrainStep(
                configuration.WorkloadConfiguration!,
                input,
                View([0.0F], 1),
                "failed",
                Active(configuration)
            )
        );
        Assert.Throws<KernelException>(() =>
            independent.Backward(
                configuration.WorkloadConfiguration!,
                exposed.ActivationCache,
                View(MeanSquaredErrorTarget, 2, 2),
                "exposed"
            )
        );

        // Then: Only weights are shared; the published state/cache remains untouched and usable.
        Assert.Same(before, training.Snapshot);
        Assert.Same(
            exposed.ActivationCache.FinalActivation.DenseOutput!.Weight.StorageIdentity,
            privateForward.ActivationCache.FinalActivation.DenseOutput!.Weight.StorageIdentity
        );
        Assert.NotNull(
            before.Engine.Backward(
                configuration.WorkloadConfiguration!,
                exposed.ActivationCache,
                View(MeanSquaredErrorTarget, 2, 2),
                "exposed"
            )
        );
        Assert.Equal(0UL, before.OptimizerState.CohortAges.UpdateCount);
    }

    private static ConfigurationRecord TrainingConfiguration(bool hybrid)
    {
        ConfigurationRecord graph = BFloat16GraphTestContext.Configuration();
        return ConfigurationRecord.Create(
            hybrid ? OptimizerFacadeTestContext.HybridModel() : graph.ModelConfiguration,
            hybrid ? new WorkloadConfiguration(1, LossIdentity.MeanSquaredError) : graph.WorkloadConfiguration,
            hybrid ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer(),
            graph.ExecutionConfiguration
        );
    }

    private static OptimizedTrainingState<BFloat16> CreateTraining(ConfigurationRecord configuration, bool hybrid)
    {
        OptimizedParameterRegistry parameters = CreateGraphEngine<BFloat16>(
            configuration,
            hybrid ? ValuesFor : ParameterValues
        ).Parameters;
        OptimizerState optimizer = OptimizerStateFactory.Create(
            configuration.OptimizerConfiguration!,
            ParameterShapePlan.Create(configuration.ModelConfiguration),
            new OptimizerParameterSourceAdapter(parameters)
        );
        return OptimizedExecutionTestContext.State<BFloat16>(configuration, parameters, optimizer);
    }

    private static TensorViewBinding TrainingInput(ConfigurationRecord configuration, bool hybrid)
    {
        if (!hybrid)
        {
            return View(Input, 2, 2);
        }

        float[] input = new float[configuration.ModelConfiguration.InputWidth];
        input[0] = 1.0F;
        input[1] = 2.0F;
        return View(input, 1, checked((ulong)input.Length));
    }

    private static FreezeSelection Active(ConfigurationRecord configuration)
    {
        return FreezeSelection.Create(
            OptimizerCohortLayout.Create(ParameterShapePlan.Create(configuration.ModelConfiguration)),
            []
        );
    }
}
