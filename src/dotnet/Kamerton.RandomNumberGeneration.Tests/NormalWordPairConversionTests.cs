using Xunit;

namespace Kamerton.RandomNumberGeneration.Tests;

/// <summary>Verifies the family leaf owns only pure PRNG-word conversion.</summary>
public sealed class WhenANormalWordPairIsConverted
{
    /// <summary>Verifies excluded radius boundaries avoid scalar math.</summary>
    [Theory]
    [InlineData(0U, 0U, Label = "radius-greater-than-one")]
    [InlineData(0U, 0x8000_0000U, Label = "radius-equals-one")]
    [InlineData(0x8000_0000U, 0x8000_0000U, Label = "radius-zero")]
    public void ShouldReturnNoValueBeforeMathWhenRadiusIsOutsideOpenDisk(uint firstWord, uint secondWord)
    {
        // Given: A word pair whose derived radius is outside the open unit disk.
        RecordingWordPairMath normalMath = new();

        // When: The pure family leaf converts the candidate pair.
        float? observed = NormalWordPairConversion.Convert(firstWord, secondWord, normalMath);

        // Then: The candidate is rejected before any strict-math operation.
        Assert.Null(observed);
        Assert.Equal(0, normalMath.OperationCount);
    }
}

internal sealed class RecordingWordPairMath : INormalMath
{
    internal int OperationCount { get; private set; }

    string INormalMath.Identity => "recording_word_pair_test_double";

    float INormalMath.Log32(float value)
    {
        OperationCount++;
        return value;
    }

    float INormalMath.Divide32(float numerator, float denominator)
    {
        OperationCount++;
        return numerator / denominator;
    }

    float INormalMath.SquareRoot32(float value)
    {
        OperationCount++;
        return value;
    }
}
