using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Optimized.Tests.Configuration;

/// <summary>Verifies shared immutable model-configuration semantics.</summary>
public sealed class ModelConfigurationTests
{
    /// <summary>Verifies native record equality covers the complete configuration value.</summary>
    [Fact]
    public void ShouldProvideValueEqualityWhenEveryFieldMatches()
    {
        // Given: two independently constructed configurations with the same values.
        ModelConfiguration expected = CreateValid();
        ModelConfiguration actual = CreateValid();

        // When: record equality compares their complete immutable state.
        bool sameValues = expected == actual;

        // Then: no hand-written comparison helper is necessary.
        Assert.True(sameValues);
        Assert.Equal(expected.GetHashCode(), actual.GetHashCode());
    }

    /// <summary>Verifies every dimension retains its required positive domain.</summary>
    [Theory]
    [InlineData(0, 32, 64, 2, 4, Label = "input_width")]
    [InlineData(8, 0, 64, 2, 4, Label = "model_width")]
    [InlineData(8, 32, 0, 2, 4, Label = "intermediate_width")]
    [InlineData(8, 32, 64, 0, 4, Label = "block_count")]
    [InlineData(8, 32, 64, 2, 0, Label = "output_width")]
    public void ShouldRejectNonpositiveDimensionsWhenConstructing(
        int inputWidth,
        int modelWidth,
        int intermediateWidth,
        int blockCount,
        int outputWidth
    )
    {
        // Given: one nonpositive dimension in an otherwise valid configuration.

        // When: the immutable value is constructed.
        void Act()
        {
            _ = new ModelConfiguration(
                inputWidth,
                modelWidth,
                intermediateWidth,
                blockCount,
                outputWidth,
                outputBias: false,
                rmsEpsilon: 1e-6
            );
        }

        // Then: the invalid domain is rejected before any allocation.
        Assert.Throws<ModelConfigurationException>(Act);
    }

    /// <summary>Verifies complete parameter-inventory arithmetic fails closed on overflow.</summary>
    [Fact]
    public void ShouldRejectInventoryOverflowWhenDimensionsAreIndividuallyValid()
    {
        // Given: individually valid dimensions whose complete parameter inventory overflows u64.

        // When: checked inventory arithmetic runs during construction.
        static void Act()
        {
            _ = new ModelConfiguration(
                int.MaxValue,
                int.MaxValue,
                int.MaxValue,
                blockCount: 100_000_000,
                int.MaxValue,
                outputBias: true,
                rmsEpsilon: 1e-6
            );
        }

        // Then: arithmetic fails closed rather than wrapping.
        Assert.Throws<ModelConfigurationException>(Act);
    }

    /// <summary>Verifies RMS epsilon is finite and strictly positive.</summary>
    [Theory]
    [InlineData(0.0, Label = "zero")]
    [InlineData(double.NaN, Label = "nan")]
    [InlineData(double.PositiveInfinity, Label = "positive_infinity")]
    public void ShouldRejectInvalidRmsEpsilonWhenConstructing(double rmsEpsilon)
    {
        // Given: a nonpositive or nonfinite RMS epsilon.

        // When: the model configuration is constructed.
        void Act()
        {
            _ = new ModelConfiguration(
                inputWidth: 8,
                modelWidth: 32,
                intermediateWidth: 64,
                blockCount: 2,
                outputWidth: 4,
                outputBias: false,
                rmsEpsilon
            );
        }

        // Then: construction refuses the value.
        Assert.Throws<ModelConfigurationException>(Act);
    }

    private static ModelConfiguration CreateValid()
    {
        return new ModelConfiguration(
            inputWidth: 8,
            modelWidth: 32,
            intermediateWidth: 64,
            blockCount: 2,
            outputWidth: 4,
            outputBias: false,
            rmsEpsilon: 1e-6
        );
    }
}
