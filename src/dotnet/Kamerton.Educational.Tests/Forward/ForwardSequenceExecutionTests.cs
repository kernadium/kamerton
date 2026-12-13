using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Executions;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Forward;

/// <summary>Shared protocol dispatch and input-count boundaries, without invented engine observations.</summary>
public sealed class ForwardSequenceExecutionTests
{
    /// <summary>
    /// The session range loops over actual work and keeps its index arithmetic safe at the fixed upper bound.
    /// </summary>
    [Fact]
    public void ShouldPreserveCycleIndexWhenAShortActualRangeEndsAtTheSessionSafetyBound()
    {
        // Given: Three actual operands, with only two callbacks requested near the declared integer safety bound.
        ForwardSequenceInput<int>[] inputs = [new(11, "first"), new(22, "second"), new(33, "third")];
        List<string> observed = [];
        // When: The range executes only its two actual units rather than iterating the declared maximum.
        int output = ForwardSequenceExecution.PredictRange(inputs, int.MaxValue - 2, 2, (value, identity) =>
        {
            observed.Add(identity);
            return value;
        });
        // Then: Exact modular cycle indexing is retained at both final valid offsets.
        Assert.Equal(["third", "first"], observed);
        Assert.Equal(11, output);
        Assert.Throws<ArgumentException>(() =>
            ForwardSequenceExecution.PredictRange(inputs, int.MaxValue, 1, (value, _) => value)
        );
    }

    /// <summary>The executor invokes every ordered operand, including the non-first final tail.</summary>
    [Fact]
    public void ShouldReturnTheLastActualResultWhenTheCycleEndsOnItsSecondInput()
    {
        // Given: Three paired operands with distinguishable values and identities.
        ForwardSequenceInput<int>[] inputs = [new(11, "first"), new(22, "second"), new(33, "third")];
        List<string> observed = [];
        // When: Eight invocations traverse two complete cycles and a partial tail.
        int output = ForwardSequenceExecution.Predict(inputs, 8, (value, identity) =>
        {
            observed.Add(identity);
            return value;
        });
        // Then: Both actual order and final-result selection are pinned independently.
        Assert.Equal(["first", "second", "third", "first", "second", "third", "first", "second"], observed);
        Assert.Equal(22, output);
    }

    /// <summary>Both absent input operands and the first excessive K are refused before any decoding.</summary>
    [Theory]
    [InlineData(0, Label = "empty-list")]
    [InlineData(2046, Label = "first-excessive-input-list")]
    public void ShouldRejectInputCountWhenItIsOutsideTheExistingResourceDomain(int count)
    {
        // Given: Metadata-only declarations, not actual tensor artifacts or a positive runtime claim.
        ArtifactReference[] inputs =
        [
            .. Enumerable
                .Range(0, count)
                .Select(index => new ArtifactReference(
                    "step_" + index.ToString("D8", CultureInfo.InvariantCulture) + "_input",
                    "kamerton:tensorpack:1.0",
                    "application/vnd.kamerton.tensorpack.v1",
                    "inputs/" + index,
                    "1",
                    index.ToString("x64", CultureInfo.InvariantCulture)
                )),
        ];
        EngineRequest request = new(
            ProtocolConstants.ContractId,
            "input-count-control",
            "forward",
            "outputs",
            EducationalExecution.BFloat16Route,
            false,
            JsonSerializer.SerializeToElement(new { }),
            inputs,
            []
        );
        // When: The shared production envelope validates K before touching payload bytes.
        ArgumentException failure = Assert.Throws<ArgumentException>(() =>
            ForwardSequenceContract.OrderedInputs(request)
        );
        // Then: Zero is not misleadingly called an exceeded maximum.
        Assert.Contains("outside its 1..2045 resource domain", failure.Message, StringComparison.Ordinal);
    }

    /// <summary>An invalid dispatch count cannot call the engine delegate even once.</summary>
    [Theory]
    [InlineData(0, Label = "zero-forward-count")]
    [InlineData(1, Label = "count-below-K")]
    [InlineData(4097, Label = "count-above-resource-domain")]
    public void ShouldRefuseDispatchBeforePredictionWhenTheForwardCountIsInvalid(int count)
    {
        // Given: Two valid operands and a delegate that would expose premature engine execution.
        ForwardSequenceInput<int>[] inputs = [new(1, "first"), new(2, "second")];
        bool called = false;
        // When: The dispatch mechanism receives a count outside K..4096.
        Assert.Throws<ArgumentException>(() => ForwardSequenceExecution.Predict(inputs, count, (value, _) =>
            {
                called = true;
                return value;
            }));
        // Then: No engine math or output occurred.
        Assert.False(called);
    }
}
