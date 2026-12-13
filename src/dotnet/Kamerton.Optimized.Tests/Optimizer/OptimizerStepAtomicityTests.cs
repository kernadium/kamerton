using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.OptimizerFacadeTestContext;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Verifies failed optimizer parameter publication leaves current state unchanged.</summary>
public sealed class WhenOptimizedOptimizerStepPublicationAborts
{
    /// <summary>Verifies early authority and late transaction refusals preserve all current state.</summary>
    /// <param name="failure">The consumer-port failure introduced into an otherwise valid step.</param>
    [Theory]
    [InlineData("stale-gradient", Label = "stale-gradient-authority")]
    [InlineData("stale-transaction", Label = "stale-transaction-authority")]
    [InlineData("missing-candidate", Label = "completion-without-candidate")]
    [InlineData("wrong-inventory", Label = "completion-with-wrong-inventory")]
    [InlineData("same-generation", Label = "completion-without-fresh-generation")]
    [InlineData("write", Label = "private-write-failure")]
    public void ShouldPreserveWholeCurrentGenerationWhenConsumerPortRefuses(string failure)
    {
        // Given: Complete current state and one independent consumer-port failure.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model());
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.Optimizer();
        OptimizerTestParameterSource source = new(plan, InitialGeneration, initialValue: 1.0F);
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        byte[] before = TensorPackCodec.WriteTensorPack(OptimizerStateRecords.CreateRecords(plan, state));
        RefusingTransaction transaction = new(plan, source, failure);
        OptimizerStepRequest request = new(
            source,
            new OptimizerTestGradientSource(
                plan,
                failure == "stale-gradient" ? OptimizerParameterGenerationId.Parse(NextGeneration) : source.GenerationId
            ),
            state,
            FreezeSelection.Create(OptimizerCohortLayout.Create(plan), [])
        );

        // When: Step preparation or private publication encounters the refusing port.
        Assert.Throws<OptimizerException>(() => OptimizerStep.Apply(plan, optimizer, request, transaction));

        // Then: Every current parameter, moment, cohort product, and generation remains exact.
        Assert.Equal(before, TensorPackCodec.WriteTensorPack(OptimizerStateRecords.CreateRecords(plan, state)));
        Assert.All(source.Snapshot(), values => Assert.All(values, value => Assert.Equal(1.0F, value)));
        Assert.Equal(InitialGeneration, state.ParameterGenerationId.Value);
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
        Assert.Equal(failure is "stale-gradient" or "stale-transaction", transaction.WriteCount == 0);
    }

    /// <summary>Verifies a failed completion cannot mutate the authenticated current generation.</summary>
    [Fact]
    public void ShouldPublishNothingWhenParameterTransactionAbortsAfterWrites()
    {
        // Given: A valid step whose transaction accepts writes but refuses completion.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model());
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.Optimizer();
        OptimizerTestParameterSource source = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        AbortingParameterTransaction transaction = new(source.GenerationId);
        OptimizerStepRequest request = new(
            source,
            new OptimizerTestGradientSource(plan, source.GenerationId),
            state,
            FreezeSelection.Create(OptimizerCohortLayout.Create(plan), [])
        );

        // When: Completion aborts after the private candidate received streamed writes.
        Assert.Throws<OptimizerException>(() => OptimizerStep.Apply(plan, optimizer, request, transaction));

        // Then: Writes occurred only in the transaction; current parameter/state stay exact.
        Assert.True(transaction.WriteCount > 0);
        Assert.Equal(Bits(1.0F), Bits(source.GetValue(0, 0)));
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
    }

    private sealed class AbortingParameterTransaction : IOptimizerParameterUpdateTransaction
    {
        internal AbortingParameterTransaction(OptimizerParameterGenerationId sourceParameterGenerationId)
        {
            SourceParameterGenerationId = sourceParameterGenerationId;
        }

        public OptimizerParameterGenerationId SourceParameterGenerationId { get; }

        internal int WriteCount { get; private set; }

        public IOptimizerParameterSource Complete(OptimizerParameterGenerationId? resetGeneration = null)
        {
            throw new OptimizerException("Test transaction aborted before publication.");
        }

        public void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> values)
        {
            WriteCount++;
        }
    }

    private sealed class RefusingTransaction : IOptimizerParameterUpdateTransaction
    {
        private readonly string failure;
        private readonly OptimizerTestParameterTransaction inner;
        private readonly OptimizerTestParameterSource source;

        internal RefusingTransaction(ParameterShapePlan plan, OptimizerTestParameterSource source, string failure)
        {
            this.failure = failure;
            this.source = source;
            inner = new OptimizerTestParameterTransaction(plan, source);
            SourceParameterGenerationId =
                failure == "stale-transaction"
                    ? OptimizerParameterGenerationId.Parse(NextGeneration)
                    : source.GenerationId;
        }

        public OptimizerParameterGenerationId SourceParameterGenerationId { get; }

        internal int WriteCount { get; private set; }

        public void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> values)
        {
            WriteCount++;
            if (failure == "write")
            {
                throw new OptimizerException("Injected private write failure.");
            }
            inner.WriteParameterBlock(parameterIndex, elementOffset, values);
        }

        public IOptimizerParameterSource Complete(OptimizerParameterGenerationId? resetGeneration = null)
        {
            return failure switch
            {
                "missing-candidate" => null!,
                "same-generation" => source,
                "wrong-inventory" => new OptimizerTestParameterSource(
                    ParameterShapePlan.Create(Model(outputBias: true)),
                    NextGeneration,
                    initialValue: 1.0F
                ),
                _ => inner.Complete(resetGeneration),
            };
        }
    }
}
