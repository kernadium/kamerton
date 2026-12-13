using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetEvent;

/// <summary>Verifies the complete closed neuron-reset event value boundary.</summary>
public sealed class NeuronResetEventValidationTests
{
    /// <summary>Verifies every slice scalar remains inside its exact integer domain.</summary>
    /// <param name="blockNumber">The candidate block number.</param>
    /// <param name="intermediateIndex">The candidate intermediate index.</param>
    /// <param name="updateCohortOrdinal">The candidate update-cohort ordinal.</param>
    /// <param name="neuronResetGeneration">The candidate reset generation.</param>
    /// <param name="expectedMessage">The expected refusal fragment.</param>
    [Theory]
    [InlineData(-1, 0, 0UL, 1, "Block number", Label = "negative-block")]
    [InlineData(0, -1, 0UL, 1, "Intermediate index", Label = "negative-intermediate")]
    [InlineData(0, 0, 0UL, 0, "[1,30023997]", Label = "zero-generation")]
    [InlineData(0, 0, 0UL, 30_023_998, "[1,30023997]", Label = "above-generation")]
    public void ShouldRefuseSliceWhenScalarIsOutsideClosedDomain(
        int blockNumber,
        int intermediateIndex,
        ulong updateCohortOrdinal,
        int neuronResetGeneration,
        string expectedMessage
    )
    {
        // Given: One slice whose named scalar is outside the canonical event domain

        // When: The factory attempts to construct the immutable slice
        void CreateSlice()
        {
            _ = NeuronResetEventTestContext.CreateSlice(
                blockNumber,
                intermediateIndex,
                updateCohortOrdinal,
                neuronResetGeneration
            );
        }

        // Then: No partial slice is exposed
        OptimizerException error = Assert.Throws<OptimizerException>(CreateSlice);
        Assert.Contains(expectedMessage, error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies the event retains the complete unsigned cohort-ordinal domain.</summary>
    [Fact]
    public void ShouldEncodeWithoutNarrowingWhenUpdateCohortOrdinalIsMaximum()
    {
        // Given: One valid slice at the maximum registered unsigned cohort ordinal
        NeuronResetEventSlice slice = NeuronResetEventTestContext.CreateSlice(updateCohortOrdinal: ulong.MaxValue);

        // When: The complete event is encoded
        string payload = System.Text.Encoding.UTF8.GetString(
            NeuronResetEventCodec.Encode(NeuronResetEventTestContext.CreateEvent([slice]))
        );

        // Then: The decimal-string wire value retains every uint64 bit
        Assert.Contains("\"update_cohort_ordinal\":\"18446744073709551615\"", payload, StringComparison.Ordinal);
    }

    /// <summary>Verifies every slice digest uses exact lowercase SHA-256 grammar.</summary>
    /// <param name="mutation">The digest-field mutation.</param>
    [Theory]
    [InlineData("up-short", Label = "up-short")]
    [InlineData("gate-uppercase", Label = "gate-uppercase")]
    [InlineData("down-nonhexadecimal", Label = "down-nonhexadecimal")]
    [InlineData("down-null", Label = "down-null")]
    public void ShouldRefuseSliceWhenDigestIsOutsideSha256Grammar(string mutation)
    {
        // Given: One slice with exactly one malformed material digest
        string? up = mutation == "up-short" ? "05" : NeuronResetEventTestContext.UpProjectionSha256;
        string? gate =
            mutation == "gate-uppercase" ? new string('A', 64) : NeuronResetEventTestContext.GateProjectionSha256;
        string? down = mutation switch
        {
            "down-nonhexadecimal" => new string('g', 64),
            "down-null" => null,
            _ => NeuronResetEventTestContext.DownProjectionSha256,
        };

        // When: The factory validates all three event-bound identities
        void CreateSlice()
        {
            _ = NeuronResetEventTestContext.CreateSlice(
                upProjectionSha256: up,
                gateProjectionSha256: gate,
                downProjectionSha256: down
            );
        }

        // Then: The malformed digest refuses complete slice construction
        OptimizerException error = Assert.Throws<OptimizerException>(CreateSlice);
        Assert.Contains("lowercase SHA-256", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies event authority identities and seed text remain closed.</summary>
    /// <param name="mutation">The event-authority mutation.</param>
    [Theory]
    [InlineData("action-null", Label = "action-null")]
    [InlineData("action-uppercase", Label = "action-uppercase")]
    [InlineData("policy-short", Label = "policy-short")]
    [InlineData("seed-prefix", Label = "seed-prefix")]
    [InlineData("seed-uppercase", Label = "seed-uppercase")]
    [InlineData("seed-short", Label = "seed-short")]
    public void ShouldRefuseEventWhenAuthorityIdentityIsInvalid(string mutation)
    {
        // Given: One otherwise complete event with one malformed authority identity
        string? action = mutation switch
        {
            "action-null" => null,
            "action-uppercase" => new string('A', 64),
            _ => NeuronResetEventTestContext.ActionIdentity,
        };
        string? policy = mutation == "policy-short" ? "01" : null;
        string? seed = mutation switch
        {
            "seed-prefix" => "1x0123456789abcdef",
            "seed-uppercase" => "0x0123456789abcdeF",
            "seed-short" => "0x0123",
            _ => "0x0123456789abcdef",
        };

        // When: The factory validates the complete event
        void CreateEvent()
        {
            _ = NeuronResetEventTestContext.CreateEvent(
                actionIdentity: action,
                policyIdentity: policy,
                parameterSeed: seed
            );
        }

        // Then: The event is refused before encoding
        Assert.Throws<OptimizerException>(CreateEvent);
    }

    /// <summary>Verifies selected slices are complete, nonempty, sorted, and unique.</summary>
    /// <param name="mutation">The selected-slice mutation.</param>
    [Theory]
    [InlineData("empty", Label = "empty")]
    [InlineData("null-member", Label = "null-member")]
    [InlineData("descending", Label = "descending")]
    [InlineData("duplicate", Label = "duplicate")]
    public void ShouldRefuseEventWhenSelectedSlicesAreNotCanonical(string mutation)
    {
        // Given: One complete event carrying a malformed selected-slice sequence
        IReadOnlyList<NeuronResetEventSlice> slices = InvalidSlices(mutation);

        // When: The event factory captures the selected sequence
        void CreateEvent()
        {
            _ = NeuronResetEventTestContext.CreateEvent(slices);
        }

        // Then: No event is exposed from an empty, partial, descending, or duplicate selection
        Assert.Throws<OptimizerException>(CreateEvent);
    }

    /// <summary>Verifies optimizer variants remain inside OPT-STATE-001.</summary>
    [Fact]
    public void ShouldRefuseEventWhenOptimizerVariantIsUnknown()
    {
        // Given: One enum value outside the closed optimizer-variant registry
        OptimizerVariant unknown = (OptimizerVariant)int.MaxValue;

        // When: The event factory validates the optimizer identity
        void CreateEvent()
        {
            _ = NeuronResetEventTestContext.CreateEvent(optimizerVariant: unknown);
        }

        // Then: The unknown variant cannot reach canonical encoding
        Assert.Throws<OptimizerException>(CreateEvent);
    }

    /// <summary>Verifies the encoder refuses an absent typed event.</summary>
    [Fact]
    public void ShouldRefuseEncodingWhenEventIsMissing()
    {
        // Given: No complete typed neuron-reset event

        // When: The codec is asked to encode the absent value
        static void Encode()
        {
            _ = NeuronResetEventCodec.Encode(null);
        }

        // Then: No payload or digest is produced
        Assert.Throws<OptimizerException>(Encode);
    }

    private static IReadOnlyList<NeuronResetEventSlice> InvalidSlices(string mutation)
    {
        NeuronResetEventSlice first = NeuronResetEventTestContext.CreateSlice(intermediateIndex: 0);
        NeuronResetEventSlice second = NeuronResetEventTestContext.CreateSlice(intermediateIndex: 1);
        return mutation switch
        {
            "empty" => [],
            "null-member" => [null!],
            "descending" => [second, first],
            "duplicate" => [first, first],
            _ => throw new InvalidOperationException("Unknown selected-slice mutation."),
        };
    }
}
