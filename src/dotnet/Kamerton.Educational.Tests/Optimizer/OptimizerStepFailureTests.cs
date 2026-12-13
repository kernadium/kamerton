using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer;

/// <summary>Verifies optimizer-step failures cannot publish partial parameter/state pairs.</summary>
public sealed class OptimizerStepFailureTests
{
    /// <summary>Null guards retain their original argument names and request-before-transaction order.</summary>
    /// <param name="missingRequest">Whether both request and transaction are missing.</param>
    /// <param name="expected">The exact first parameter name.</param>
    [Theory]
    [InlineData(true, "request", Label = "request-before-transaction")]
    [InlineData(false, "parameterUpdateTransaction", Label = "null-transaction")]
    public void ShouldKeepArgumentRefusalWhenStepInputIsMissing(bool missingRequest, string expected)
    {
        // Given: A configured optimizer and a missing boundary input, not an invalid admitted step.
        OptimizerStepFixture fixture = OptimizerStepTestData.Create(OptimizerVariant.AdamW32, firstGradient: 0.5F);
        AdamWOptimizer optimizer = new(fixture.Optimizer, fixture.Plan);
        // When: The boundary sees the original simultaneous-null ordering.
        ArgumentNullException error = Assert.Throws<ArgumentNullException>(() =>
            optimizer.Step(missingRequest ? null! : Request(fixture), null!)
        );
        // Then: No null dereference or transaction work replaces the previous refusal.
        Assert.Equal(expected, error.ParamName);
        AssertCurrentInputsUnchanged(fixture);
    }

    /// <summary>Plan admission still wins over a simultaneously absent configuration.</summary>
    [Fact]
    public void ShouldKeepPlanArgumentNameWhenOptimizerConstructionInputsAreMissing()
    {
        // Given: Neither source of configured optimizer authority exists.
        // When: Construct an optimizer with both arguments missing.
        ArgumentNullException error = Assert.Throws<ArgumentNullException>(() => new AdamWOptimizer(null!, null!));
        // Then: The missing parameter plan is reported first.
        Assert.Equal("parameterPlan", error.ParamName);
    }

    /// <summary>Verifies stale transaction identity refuses before candidate streaming.</summary>
    [Fact]
    public void ShouldRejectBeforeWritesWhenTransactionGenerationIsStale()
    {
        // Given: Valid parameters, gradients, and state but a stale update transaction
        OptimizerStepFixture fixture = OptimizerStepTestData.Create(OptimizerVariant.AdamW32, firstGradient: 0.5F);
        RecordingFailureTransaction transaction = new(
            OptimizerParameterGenerationId.Parse(new string('f', 64)),
            failOnParameterIndex: null,
            failOnComplete: false
        );
        OptimizerStepRequest request = Request(fixture);

        // When: The apply boundary authenticates all generation relationships
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            new AdamWOptimizer(fixture.Optimizer, fixture.Plan).Step(request, transaction)
        );

        // Then: The stale relationship refuses before any private candidate write
        Assert.Contains("transaction", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, transaction.WriteCount);
        Assert.Equal(0, transaction.CompleteCount);
        AssertCurrentInputsUnchanged(fixture);
    }

    /// <summary>Verifies a late final-parameter failure cannot expose partial results.</summary>
    [Fact]
    public void ShouldPreserveInputsWhenFinalParameterWriteFails()
    {
        // Given: A transaction that accepts the complete prefix then fails on the last parameter
        OptimizerStepFixture fixture = OptimizerStepTestData.Create(OptimizerVariant.AdamW32, firstGradient: 0.5F);
        RecordingFailureTransaction transaction = new(
            fixture.State.ParameterGenerationId,
            failOnParameterIndex: fixture.Plan.Count - 1,
            failOnComplete: false
        );

        // When: Candidate streaming reaches the injected late write failure
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            new AdamWOptimizer(fixture.Optimizer, fixture.Plan).Step(Request(fixture), transaction)
        );

        // Then: Completion never runs and neither immutable input has changed
        Assert.Contains("injected late write", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.True(transaction.WriteCount >= fixture.Plan.Count);
        Assert.Equal(0, transaction.CompleteCount);
        AssertCurrentInputsUnchanged(fixture);
    }

    /// <summary>Verifies completion failure cannot return the independently built state.</summary>
    [Fact]
    public void ShouldPreserveInputsWhenParameterCompletionFails()
    {
        // Given: A transaction that accepts every write but refuses final completion
        OptimizerStepFixture fixture = OptimizerStepTestData.Create(OptimizerVariant.AdamW32, firstGradient: 0.5F);
        RecordingFailureTransaction transaction = new(
            fixture.State.ParameterGenerationId,
            failOnParameterIndex: null,
            failOnComplete: true
        );

        // When: The parameter candidate refuses at its only completion boundary
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            new AdamWOptimizer(fixture.Optimizer, fixture.Plan).Step(Request(fixture), transaction)
        );

        // Then: Exactly one failed completion occurs and no source object is mutated
        Assert.Contains("injected completion", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.True(transaction.WriteCount >= fixture.Plan.Count);
        Assert.Equal(1, transaction.CompleteCount);
        AssertCurrentInputsUnchanged(fixture);
    }

    private static void AssertCurrentInputsUnchanged(OptimizerStepFixture fixture)
    {
        Assert.Equal(
            0x3F80_0000,
            BitConverter.SingleToInt32Bits(OptimizerStepTestData.ParameterValues(fixture.Parameters, 0)[0])
        );
        Assert.Equal(0UL, fixture.State.CohortAges.UpdateCount);
        Binary32MomentStorage first = Assert.IsType<Binary32MomentStorage>(fixture.State.Payload[0].FirstMoment);
        Assert.Equal(0, BitConverter.SingleToInt32Bits(first.Values[0]));
    }

    private static OptimizerStepRequest Request(OptimizerStepFixture fixture)
    {
        return new OptimizerStepRequest(
            new OptimizerParameterSourceAdapter(fixture.Parameters),
            new OptimizerGradientSourceAdapter(fixture.Gradients),
            fixture.State,
            OptimizerStepTestData.EmptyFreeze(fixture.Plan)
        );
    }
}

internal sealed class RecordingFailureTransaction : IOptimizerParameterUpdateTransaction
{
    private readonly bool failOnComplete;
    private readonly int? failOnParameterIndex;

    internal RecordingFailureTransaction(
        OptimizerParameterGenerationId sourceParameterGenerationId,
        int? failOnParameterIndex,
        bool failOnComplete
    )
    {
        SourceParameterGenerationId = sourceParameterGenerationId;
        this.failOnParameterIndex = failOnParameterIndex;
        this.failOnComplete = failOnComplete;
    }

    internal int CompleteCount { get; private set; }

    internal int WriteCount { get; private set; }

    public OptimizerParameterGenerationId SourceParameterGenerationId { get; }

    public IOptimizerParameterSource Complete(OptimizerParameterGenerationId? resetGeneration = null)
    {
        CompleteCount++;
        throw new OptimizerException(
            failOnComplete ? "Injected completion failure." : "Recording transaction has no publishable candidate."
        );
    }

    public void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> values)
    {
        _ = elementOffset;
        _ = values;
        WriteCount++;
        if (parameterIndex == failOnParameterIndex)
        {
            throw new OptimizerException("Injected late write failure.");
        }
    }
}
