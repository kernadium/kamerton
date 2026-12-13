using System;
using System.Collections.Concurrent;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.OptimizerFacadeTestContext;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>
/// Verifies the q8 optimizer step gives the same bytes and the same refusals whatever its worker count.
/// </summary>
public sealed class WhenOptimizedQ8OptimizerWorkerCountVaries
{
    private const int InputWidth = 2050;
    private const int BlockSize = 256;
    private const ulong EarlyBlock = 3;
    private const ulong LateBlock = 12;

    /// <summary>Verifies codes, scales, moments and parameters are byte-identical to the one-worker result.</summary>
    /// <param name="workerCount">The number of workers the step may use at once.</param>
    [Theory]
    [InlineData(2, Label = "two-workers")]
    [InlineData(7, Label = "seven-workers-uneven-chunks")]
    [InlineData(64, Label = "more-workers-than-blocks")]
    public void ShouldProduceByteIdenticalCandidateWhenWorkerCountDiffers(int workerCount)
    {
        // Given: A q8 tensor of 17 blocks with an uneven last block, one frozen cohort and patterned values
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(inputWidth: InputWidth));
        StepResult oneWorker = Run(plan, 1, new PatternedGradientSource(plan), freeze: ["0"]);

        // When: The same step runs with more workers
        StepResult manyWorkers = Run(plan, workerCount, new PatternedGradientSource(plan), freeze: ["0"]);

        // Then: Every parameter, every q8 code and scale and every cohort product is the same bytes
        Assert.Equal(oneWorker.State, manyWorkers.State);
        Assert.Equal(oneWorker.Parameters.Length, manyWorkers.Parameters.Length);
        for (int parameter = 0; parameter < oneWorker.Parameters.Length; parameter++)
        {
            Assert.Equal(
                Array.ConvertAll(oneWorker.Parameters[parameter], Bits),
                Array.ConvertAll(manyWorkers.Parameters[parameter], Bits)
            );
        }
    }

    /// <summary>
    /// Verifies the one-worker step really updates the unfrozen blocks, so the comparison is not of nothing.
    /// </summary>
    [Fact]
    public void ShouldChangeUnfrozenBlocksAndHoldFrozenOnesWhenOneWorkerRuns()
    {
        // Given: The q8 tensor of 17 blocks with its first cohort (rows of 2,050 elements) frozen
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(inputWidth: InputWidth));
        float[][] before = PatternedValues(plan);

        // When: One worker runs the step
        StepResult result = Run(plan, 1, new PatternedGradientSource(plan), freeze: ["0"]);

        // Then: The frozen first element holds and the first element of the other cohort changes
        Assert.Equal(Bits(before[0][0]), Bits(result.Parameters[0][0]));
        Assert.NotEqual(Bits(before[0][InputWidth + 5]), Bits(result.Parameters[0][InputWidth + 5]));
    }

    /// <summary>Verifies a refusal in an early block wins over one in a later block, as with one worker.</summary>
    /// <param name="workerCount">The number of workers the step may use at once.</param>
    [Theory]
    [InlineData(1, Label = "one-worker")]
    [InlineData(2, Label = "two-workers")]
    [InlineData(7, Label = "seven-workers")]
    [InlineData(64, Label = "more-workers-than-blocks")]
    public void ShouldRefuseWithTheEarlyBlockAndWriteNothingWhenTwoBlocksRefuse(int workerCount)
    {
        // Given: An overflow in block 3 and, on the second read only, a failing gradient source in block 12
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(inputWidth: InputWidth));
        PatternedGradientSource gradients = new(plan)
        {
            OverflowElement = EarlyBlock * BlockSize + 10,
            FailOnSecondReadOfBlock = LateBlock,
        };

        // When: The step runs with the stated number of workers
        (Exception refusal, int writeCount) = RunRefused(plan, gradients, workerCount);

        // Then: It is the overflow of the early block, not the late failure, and no block reached the transaction
        Assert.IsType<NonFiniteException>(refusal);
        Assert.Contains("gradient square", refusal.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, writeCount);
    }

    /// <summary>Verifies a refusal in the last blocks alone is the same refusal whatever the worker count.</summary>
    /// <param name="workerCount">The number of workers the step may use at once.</param>
    [Theory]
    [InlineData(1, Label = "one-worker")]
    [InlineData(2, Label = "two-workers")]
    [InlineData(7, Label = "seven-workers")]
    [InlineData(64, Label = "more-workers-than-blocks")]
    public void ShouldRefuseWithTheLateBlockAndWriteNothingWhenOnlyItRefuses(int workerCount)
    {
        // Given: An overflow in block 12 only
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(inputWidth: InputWidth));
        PatternedGradientSource gradients = new(plan) { OverflowElement = LateBlock * BlockSize + 10 };

        // When: The step runs with the stated number of workers
        (Exception refusal, int writeCount) = RunRefused(plan, gradients, workerCount);

        // Then: The refusal is the same overflow, and no block reached the transaction
        Assert.IsType<NonFiniteException>(refusal);
        Assert.Contains("gradient square", refusal.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, writeCount);
    }

    /// <summary>Verifies a worker count below one is refused before any block is read or written.</summary>
    /// <param name="workerCount">The refused number of workers.</param>
    [Theory]
    [InlineData(0, Label = "zero-workers")]
    [InlineData(-1, Label = "negative-workers")]
    public void ShouldRefuseTheStepWhenWorkerCountIsBelowOne(int workerCount)
    {
        // Given: A valid q8 tensor and patterned gradients
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(inputWidth: InputWidth));
        PatternedGradientSource gradients = new(plan);

        // When: The step runs with a worker count below one
        (Exception refusal, int writeCount) = RunRefused(plan, gradients, workerCount);

        // Then: The count is refused as out of range and nothing reached the transaction
        Assert.IsType<ArgumentOutOfRangeException>(refusal);
        Assert.Equal(0, writeCount);
    }

    private static (Exception Refusal, int WriteCount) RunRefused(
        ParameterShapePlan plan,
        PatternedGradientSource gradients,
        int workerCount
    )
    {
        OptimizerTestParameterSource source = new(plan, InitialGeneration, PatternedValues(plan));
        gradients.SourceGeneration = source.GenerationId;
        OptimizerConfiguration optimizer = HybridOptimizer();
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        OptimizerTestParameterTransaction transaction = new(plan, source);
        OptimizerStepRequest request = new(
            source,
            gradients,
            state,
            FreezeSelection.Create(OptimizerCohortLayout.Create(plan), [])
        );
        Exception refusal = Assert.ThrowsAny<Exception>(() =>
            OptimizerStep.Apply(plan, optimizer, request, transaction, workerCount)
        );
        return (refusal, transaction.WriteCount);
    }

    private static StepResult Run(
        ParameterShapePlan plan,
        int workerCount,
        PatternedGradientSource gradients,
        string[] freeze
    )
    {
        OptimizerTestParameterSource source = new(plan, InitialGeneration, PatternedValues(plan));
        gradients.SourceGeneration = source.GenerationId;
        OptimizerConfiguration optimizer = HybridOptimizer();
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        OptimizerStepCandidate candidate = OptimizerStep.Apply(
            plan,
            optimizer,
            new OptimizerStepRequest(
                source,
                gradients,
                state,
                FreezeSelection.Create(OptimizerCohortLayout.Create(plan), freeze)
            ),
            new OptimizerTestParameterTransaction(plan, source),
            workerCount
        );
        OptimizerTestParameterSource next = Assert.IsType<OptimizerTestParameterSource>(candidate.ParameterSource);
        return new StepResult(
            next.Snapshot(),
            TensorPackCodec.WriteTensorPack(OptimizerStateRecords.CreateRecords(plan, candidate.OptimizerState))
        );
    }

    private static float[][] PatternedValues(ParameterShapePlan plan)
    {
        float[][] values = new float[plan.Count][];
        for (int parameter = 0; parameter < values.Length; parameter++)
        {
            values[parameter] = new float[checked((int)plan[parameter].Shape.ElementCount)];
            for (int element = 0; element < values[parameter].Length; element++)
            {
                values[parameter][element] = ((((element * 37) + (parameter * 11)) % 101) - 50) / 64.0F;
            }
        }

        return values;
    }

    private readonly record struct StepResult(float[][] Parameters, byte[] State);

    /// <summary>Patterned finite gradients, with an optional overflow and an optional late failing read.</summary>
    private sealed class PatternedGradientSource(ParameterShapePlan plan) : IOptimizerGradientSource
    {
        private readonly ConcurrentDictionary<ulong, int> reads = [];

        internal ulong? OverflowElement { get; init; }

        internal ulong? FailOnSecondReadOfBlock { get; init; }

        internal OptimizerParameterGenerationId SourceGeneration { get; set; } = null!;

        public int Count => plan.Count;

        public OptimizerParameterGenerationId SourceParameterGenerationId => SourceGeneration;

        public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
        {
            ParameterShapeDescriptor descriptor = plan[index];
            return new OptimizerRegistryEntryDescriptor(descriptor.Name, descriptor.Shape);
        }

        public void CopyGradientBlock(int index, ulong elementOffset, Span<float> destination)
        {
            for (int element = 0; element < destination.Length; element++)
            {
                destination[element] = (((int)elementOffset + element) * 13 + index * 7) % 97 / 32.0F - 1.5F;
            }

            if (index != 0)
            {
                return;
            }

            if (
                OverflowElement is ulong overflow
                && overflow >= elementOffset
                && overflow < elementOffset + (ulong)destination.Length
            )
            {
                destination[checked((int)(overflow - elementOffset))] = 3.0E20F;
            }

            if (
                FailOnSecondReadOfBlock is ulong block
                && elementOffset == block * BlockSize
                && reads.AddOrUpdate(elementOffset, 1, static (_, count) => count + 1) >= 2
            )
            {
                throw new InvalidOperationException("Late block " + block + " failed.");
            }
        }
    }
}
