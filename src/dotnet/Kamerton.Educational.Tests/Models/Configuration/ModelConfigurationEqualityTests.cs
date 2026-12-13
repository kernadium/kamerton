using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Educational.Tests.Models.Configuration;

/// <summary>Verifies model configuration value identity.</summary>
public sealed class WhenModelConfigurationsAreCompared
{
    /// <summary>Verifies independently constructed configurations use value equality.</summary>
    [Fact]
    public void ShouldCompareEqualWhenEveryConfigurationValueMatches()
    {
        // Given: Two independently constructed configurations with the same values.
        ModelConfiguration left = Create(rmsEpsilon: 1.0E-6);
        ModelConfiguration right = Create(rmsEpsilon: 1.0E-6);

        // When: The configurations are compared through the record equality contract.
        bool equal = left == right;

        // Then: Equality and hashing identify the same configuration value.
        Assert.True(equal);
        Assert.Equal(left, right);
        Assert.Equal(left.GetHashCode(), right.GetHashCode());
    }

    /// <summary>Verifies equality detects a changed graph-defining value.</summary>
    [Fact]
    public void ShouldCompareUnequalWhenAnyConfigurationValueDiffers()
    {
        // Given: Two configurations that differ in one graph-defining value.
        ModelConfiguration left = Create(rmsEpsilon: 1.0E-6);
        ModelConfiguration right = Create(rmsEpsilon: 1.0E-5);

        // When: The configurations are compared through the record equality contract.
        bool equal = left == right;

        // Then: They remain distinct configuration values.
        Assert.False(equal);
        Assert.NotEqual(left, right);
    }

    private static ModelConfiguration Create(double rmsEpsilon)
    {
        return new ModelConfiguration(
            inputWidth: 2,
            modelWidth: 3,
            intermediateWidth: 4,
            blockCount: 1,
            outputWidth: 5,
            outputBias: false,
            rmsEpsilon: rmsEpsilon
        );
    }
}
