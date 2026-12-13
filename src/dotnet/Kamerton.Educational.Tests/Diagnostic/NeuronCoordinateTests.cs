using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Diagnostic;

/// <summary>A neuron coordinate is an unbound value, not model or generation authority.</summary>
public sealed class NeuronCoordinateTests
{
    /// <summary>Raw indices refuse at admission using optimizer messages, with block checked before neuron.</summary>
    /// <param name="blockNumber">The raw wire block index.</param>
    /// <param name="intermediateIndex">The raw wire neuron index.</param>
    /// <param name="expected">The exact expected first refusal.</param>
    [Theory]
    [InlineData(-1, -1, "block_number must be a nonnegative integer.", Label = "both-negative-block-first")]
    [InlineData(-1, 0, "block_number must be a nonnegative integer.", Label = "raw-negative-block")]
    [InlineData(0, -1, "intermediate_index must be a nonnegative integer.", Label = "raw-negative-neuron")]
    public void ShouldPreserveExactOrderWhenRawIndicesEnterTheTypedBoundary(
        int blockNumber,
        int intermediateIndex,
        string expected
    )
    {
        // Given: Untrusted raw indices, not a forged or unchecked coordinate.
        // When: The production optimizer admission constructs the typed value.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            NeuronCoordinateAdmission.Read(blockNumber, intermediateIndex)
        );
        // Then: The exact role-specific message and block-before-neuron refusal order are enforced.
        Assert.Equal(expected, error.Message);
    }

    /// <summary>The all-zero value is a meaningful first-neuron coordinate without constructor execution.</summary>
    [Fact]
    public void ShouldIdentifyTheFirstNeuronWhenTheDefaultCoordinateIsUsed()
    {
        // Given: A readonly coordinate's unavoidable default value.
        NeuronCoordinate coordinate = default;
        // When: Its two unbound ordinals are read and compared with explicit construction.
        NeuronCoordinate explicitFirst = new(0, 0);
        // Then: No reference or partially populated optional field is needed.
        Assert.Equal(0, coordinate.BlockNumber);
        Assert.Equal(0, coordinate.IntermediateIndex);
        Assert.Equal(explicitFirst, coordinate);
        Assert.Equal(explicitFirst.GetHashCode(), coordinate.GetHashCode());
    }

    /// <summary>Negative ordinals still refuse before a model can admit a range.</summary>
    /// <param name="blockNumber">The unbound block ordinal.</param>
    /// <param name="intermediateIndex">The unbound intermediate-neuron ordinal.</param>
    [Theory]
    [InlineData(-1, 0, Label = "negative-block")]
    [InlineData(0, -1, Label = "negative-intermediate")]
    public void ShouldPreserveRefusalWhenEitherCoordinateIsNegative(int blockNumber, int intermediateIndex)
    {
        // Given: One negative ordinal that cannot identify any GRAPH-001 neuron.
        // When: The same coordinate admission runs on the value representation.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            new NeuronCoordinate(blockNumber, intermediateIndex)
        );
        // Then: The original public-facing reason is preserved without introducing model authority.
        Assert.Equal("Diagnostic reset coordinates must be nonnegative integers.", error.Message);
    }
}
