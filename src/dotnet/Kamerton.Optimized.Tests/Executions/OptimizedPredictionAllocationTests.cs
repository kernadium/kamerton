using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Graph;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Checks that a prepared prediction runs its forwards without allocating.</summary>
[Collection(nameof(SerialAllocationMeasurements))]
[Trait("Category", "Allocation")]
public sealed class OptimizedPredictionAllocationTests
{
    private const int Forwards = SerialAllocationMeasurements.MeasuredIterations;

    private readonly record struct AllocationScenario(
        ModelConfiguration Model,
        Dictionary<string, FloatTensor<float>> Parameters,
        int BatchSize,
        float[] InputValues,
        string BatchLabel,
        int WarmupCount,
        int MeasuredCount,
        int ElementwiseMaximumDegree = 0
    );

    /// <summary>Long runs repeat one prepared prediction, so a forward must leave nothing for the collector.</summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldNotAllocateWhenAPreparedPredictionRepeats(bool bfloat16)
    {
        // Given: the two-block fixture with two batch rows, prepared once on the requested storage route.
        ModelConfiguration model = Model();
        AllocationScenario scenario = new(
            Model: model,
            Parameters: Parameters(model),
            BatchSize: 2,
            InputValues: OptimizedGraphKnownAnswerData.Input,
            BatchLabel: "repeated",
            WarmupCount: Forwards,
            MeasuredCount: Forwards
        );
        // When: its forward repeats after warming up.
        long allocated = bfloat16 ? MeasureForwards<BFloat16>(scenario) : MeasureForwards<float>(scenario);
        // Then: the calling thread allocates nothing beyond bounded thread-pool growth.
        Assert.InRange(allocated, 0, SerialAllocationMeasurements.ThreadPoolGrowthAllowanceBytes);
    }

    /// <summary>
    /// Deeper multi-block predictions must not grow per-step caller allocations across batch 1 and batch 16.
    /// </summary>
    [Theory]
    [InlineData(false, 1, Label = "fp32-batch1")]
    [InlineData(true, 1, Label = "bf16-batch1")]
    [InlineData(false, 16, Label = "fp32-batch16")]
    [InlineData(true, 16, Label = "bf16-batch16")]
    public void ShouldNotGrowAllocationsWhenPreparedMultiBlockPredictionRepeats(bool bfloat16, int batchSize)
    {
        // Given: a four-block width-64 model with scalar head prepared once for the requested dtype and batch size.
        ModelConfiguration model = new(
            inputWidth: 16,
            modelWidth: 64,
            intermediateWidth: 128,
            blockCount: 4,
            outputWidth: 1,
            outputBias: false,
            rmsEpsilon: 1e-5
        );
        float[] inputValues = new float[checked(batchSize * model.InputWidth)];
        for (int index = 0; index < inputValues.Length; index++)
        {
            inputValues[index] = ((index % 17) - 8) * 0.0625F;
        }
        AllocationScenario scenario = new(
            Model: model,
            Parameters: Parameters(model, hybrid: true),
            BatchSize: batchSize,
            InputValues: inputValues,
            BatchLabel: "scaled-repeated",
            WarmupCount: Forwards,
            MeasuredCount: Forwards
        );
        // When: prepared prediction repeats after warming up.
        long allocated = bfloat16 ? MeasureForwards<BFloat16>(scenario) : MeasureForwards<float>(scenario);
        // Then: the calling thread allocates nothing beyond bounded thread-pool growth.
        Assert.InRange(allocated, 0, SerialAllocationMeasurements.ThreadPoolGrowthAllowanceBytes);
    }

    /// <summary>
    /// When non-projection kernels use multiple workers, prepared predictions must reuse
    /// their scheduler without allocating.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-parallel")]
    [InlineData(true, Label = "bf16-parallel")]
    public void ShouldNotAllocateWhenPreparedParallelNonProjectionPredictionRepeats(bool bfloat16)
    {
        // Given: A four-worker ceiling makes both widths select multiple workers on any host.
        const int BatchSize = 16;
        const int ModelWidth = 256;
        const int IntermediateWidth = 512;
        const int ParallelWorkers = 4;
        Assert.True(ParallelRowExecution.EffectiveElementwiseDegree(BatchSize, ModelWidth, ParallelWorkers) >= 2);
        Assert.True(
            ParallelRowExecution.EffectiveElementwiseDegree(BatchSize, IntermediateWidth, ParallelWorkers) >= 2
        );
        ModelConfiguration model = new(
            inputWidth: 64,
            modelWidth: ModelWidth,
            intermediateWidth: IntermediateWidth,
            blockCount: 2,
            outputWidth: 1,
            outputBias: false,
            rmsEpsilon: 1e-5
        );
        float[] inputValues = new float[checked(BatchSize * model.InputWidth)];
        for (int index = 0; index < inputValues.Length; index++)
        {
            inputValues[index] = ((index % 17) - 8) * 0.0625F;
        }
        AllocationScenario scenario = new(
            Model: model,
            Parameters: Parameters(model, hybrid: true),
            BatchSize: BatchSize,
            InputValues: inputValues,
            BatchLabel: "parallel-repeated",
            WarmupCount: 200,
            MeasuredCount: Forwards,
            ElementwiseMaximumDegree: ParallelWorkers
        );
        // When: Prepared prediction repeats across parallel RMSNorm, SwiGLU, and Residual kernels after warming up.
        long allocated = bfloat16 ? MeasureForwards<BFloat16>(scenario) : MeasureForwards<float>(scenario);
        // Then: The calling thread allocates nothing beyond bounded thread-pool growth.
        Assert.InRange(allocated, 0, SerialAllocationMeasurements.ThreadPoolGrowthAllowanceBytes);
    }

    private static long MeasureForwards<TStorage>(AllocationScenario scenario)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> owner = OptimizedExecution.CreateGraph<TStorage>(
            scenario.Model,
            Execution<TStorage>(),
            scenario.Parameters
        );
        using OptimizedPreparedPrediction<TStorage> prepared =
            scenario.ElementwiseMaximumDegree == 0
                ? owner.PreparePrediction(new(scenario.BatchSize, null))
                : owner.PreparePrediction(new(scenario.BatchSize, null), scenario.ElementwiseMaximumDegree);
        TensorViewBinding input = View<TStorage>(
            scenario.InputValues,
            (ulong)scenario.BatchSize,
            (ulong)scenario.Model.InputWidth
        );
        BatchIdentity identity = BatchIdentity.Parse(scenario.BatchLabel);
        TStorage[] output = new TStorage[checked(scenario.BatchSize * scenario.Model.OutputWidth)];
        for (int forward = 0; forward < scenario.WarmupCount; forward++)
        {
            prepared.PredictInto(input, identity, output);
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int forward = 0; forward < scenario.MeasuredCount; forward++)
        {
            prepared.PredictInto(input, identity, output);
        }

        return GC.GetAllocatedBytesForCurrentThread() - before;
    }
}
