using System;
using System.IO;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Simd;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.TrainingState;

/// <summary>Fresh native owners repeat complete training state across vector/tail and q8 extents.</summary>
public sealed class FreshTrainingRepeatabilityTests
{
    /// <summary>
    /// Verifies independent seed initialization and two updates publish identical checkpoint members.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adamw32")]
    [InlineData(true, false, Label = "bf16-adamw32")]
    [InlineData(false, true, Label = "fp32-q8")]
    [InlineData(true, true, Label = "bf16-q8")]
    public void ShouldKeepCompleteCheckpointWhenFreshTrainingRunsRepeat(bool bfloat16, bool hybrid)
    {
        // Given: Rows exceed this host's requested degree; vector tails and genuine q8 extents remain present.
        int requestedDegree = Environment.ProcessorCount;
        int batchSize = Math.Max(7, checked(requestedDegree + 3));
        int width = hybrid ? 67 : SimdExecution.LaneCount + 3;
        ModelConfiguration model = new(width, width, width, 1, width, true, 1.0E-6);
        OptimizerConfiguration optimizer = hybrid
            ? OptimizerFacadeTestContext.HybridOptimizer()
            : OptimizerFacadeTestContext.Optimizer();
        Func<OptimizedExecutionCheckpoint> run = bfloat16
            ? () => RunFresh<BFloat16>(model, optimizer, batchSize)
            : () => RunFresh<float>(model, optimizer, batchSize);
        TestContext.Current.TestOutputHelper!.WriteLine(
            $"requested_degree={requestedDegree}; batch_effective_degree={Math.Min(requestedDegree, batchSize)}; "
                + $"parameter_effective_degree={Math.Min(requestedDegree, width)}; "
                + $"vector_lane_count={SimdExecution.LaneCount}; width={width}; batch={batchSize}; "
                + $"whole_step_parallel_evidence={requestedDegree > 1}"
        );

        // When: Two fresh native owners train twice from equivalent independently owned inputs.
        using OptimizedExecutionCheckpoint firstState = run();
        using OptimizedExecutionCheckpoint secondState = run();

        // Then: Complete checkpoint bytes and identities agree without adopting another run's state.
        Assert.Equal(2UL, firstState.UpdateCount);
        Assert.Equal(firstState.UpdateCount, secondState.UpdateCount);
        Assert.Equal(firstState.ParameterGenerationId, secondState.ParameterGenerationId);
        Assert.Equal(firstState.ConfigurationSha256, secondState.ConfigurationSha256);
        Assert.Equal(
            InitializationRecordCodec.Encode(firstState.InitializationRecord),
            InitializationRecordCodec.Encode(secondState.InitializationRecord)
        );
        Assert.Equal(firstState.LastResetEventSha256, secondState.LastResetEventSha256);
        Assert.Equal(firstState.LastResetEventPayload.ToArray(), secondState.LastResetEventPayload.ToArray());
        AssertMembers(firstState, secondState);
    }

    private static OptimizedExecutionCheckpoint RunFresh<TStorage>(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        int batchSize
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> native = InitializedTraining<TStorage>(model, Execution<TStorage>(), optimizer);
        TensorViewBinding input = View<TStorage>(
            Values(checked(batchSize * model.InputWidth)),
            (ulong)batchSize,
            (ulong)model.InputWidth
        );
        TensorViewBinding target = View<TStorage>(
            Values(checked(batchSize * model.OutputWidth)),
            (ulong)batchSize,
            (ulong)model.OutputWidth
        );
        for (int step = 0; step < 2; step++)
        {
            _ = native.TrainStep(Workload(input), input, target, "fresh");
        }

        return native.DumpState();
    }

    private static void AssertMembers(OptimizedExecutionCheckpoint first, OptimizedExecutionCheckpoint second)
    {
        Func<Stream>[] firstMembers =
        [
            first.OpenParameters,
            first.OpenOptimizerDescriptor,
            first.OpenOptimizerState,
            first.OpenGenerationLedger,
        ];
        Func<Stream>[] secondMembers =
        [
            second.OpenParameters,
            second.OpenOptimizerDescriptor,
            second.OpenOptimizerState,
            second.OpenGenerationLedger,
        ];
        for (int index = 0; index < firstMembers.Length; index++)
        {
            Assert.Equal(
                PersistedExecutionInputs.ReadMember(firstMembers[index]),
                PersistedExecutionInputs.ReadMember(secondMembers[index])
            );
        }
    }

    private static float[] Values(int count)
    {
        float[] values = new float[count];
        for (int index = 0; index < count; index++)
        {
            values[index] = ((index % 13) - 6) * 0.03125F;
        }

        return values;
    }
}
