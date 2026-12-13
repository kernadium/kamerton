using System;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Educational.Tests.Models.Configuration;

/// <summary>Verifies the closed immutable GRAPH-001 model configuration.</summary>
public sealed class WhenAModelConfigurationIsCreated
{
    /// <summary>Verifies every required value is retained without an implicit default.</summary>
    [Theory]
    [InlineData(false, Label = "no-bias")]
    [InlineData(true, Label = "with-bias")]
    public void ShouldRetainExactFieldsWhenAllValuesAreValid(bool outputBias)
    {
        // Given: The complete seven-field model with either registered head-bias choice.

        // When: The immutable model configuration is constructed.
        ModelConfiguration configuration = new(
            inputWidth: 3,
            modelWidth: 5,
            intermediateWidth: 7,
            blockCount: 2,
            outputWidth: 11,
            outputBias: outputBias,
            rmsEpsilon: 1.0E-6
        );

        // Then: Every required field is retained with its exact identity and value.
        Assert.Equal(3, configuration.InputWidth);
        Assert.Equal(5, configuration.ModelWidth);
        Assert.Equal(7, configuration.IntermediateWidth);
        Assert.Equal(2, configuration.BlockCount);
        Assert.Equal(11, configuration.OutputWidth);
        Assert.Equal(outputBias, configuration.OutputBias);
        Assert.Equal(1.0E-6, configuration.RmsEpsilon);
    }

    /// <summary>Verifies all positive GRAPH-001 integer fields refuse zero.</summary>
    [Theory]
    [InlineData("inputWidth", Label = "input-width")]
    [InlineData("modelWidth", Label = "model-width")]
    [InlineData("intermediateWidth", Label = "intermediate-width")]
    [InlineData("blockCount", Label = "block-count")]
    [InlineData("outputWidth", Label = "output-width")]
    public void ShouldRejectZeroWhenPositiveDimensionIsRequired(string field)
    {
        // Given: A model field set with exactly one required positive dimension set to zero.
        int inputWidth = field == "inputWidth" ? 0 : 1;
        int modelWidth = field == "modelWidth" ? 0 : 1;
        int intermediateWidth = field == "intermediateWidth" ? 0 : 1;
        int blockCount = field == "blockCount" ? 0 : 1;
        int outputWidth = field == "outputWidth" ? 0 : 1;

        // When: Model configuration construction validates the field set.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            new ModelConfiguration(
                inputWidth,
                modelWidth,
                intermediateWidth,
                blockCount,
                outputWidth,
                outputBias: false,
                rmsEpsilon: 1.0E-6
            )
        );

        // Then: Validation rejects and names the zero-valued field.
        Assert.Equal(field, error.ParamName);
    }

    /// <summary>Verifies the shared positive-dimension guard rejects values below zero too.</summary>
    [Fact]
    public void ShouldRejectNegativeValueWhenPositiveDimensionIsRequired()
    {
        // Given: A model field set with a negative input width.
        const int InputWidth = -1;

        // When: Model configuration construction validates the field set.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            new ModelConfiguration(
                InputWidth,
                modelWidth: 1,
                intermediateWidth: 1,
                blockCount: 1,
                outputWidth: 1,
                outputBias: false,
                rmsEpsilon: 1.0E-6
            )
        );

        // Then: Validation rejects and names the negative input width.
        Assert.Equal("inputWidth", error.ParamName);
    }

    /// <summary>Verifies the eight-digit block-name domain is not widened.</summary>
    [Fact]
    public void ShouldRejectValueWhenBlockCountExceedsEightDigitDomain()
    {
        // Given: A block count just beyond the eight-digit naming domain.
        const int BlockCount = 100_000_001;

        // When: A model configuration is constructed with the oversized count.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            Configuration(blockCount: BlockCount)
        );

        // Then: Validation rejects the block count at the frozen maximum.
        Assert.Equal("blockCount", error.ParamName);
        Assert.Contains("100000000", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies nonpositive and nonfinite normalization stabilizers are refused.</summary>
    [Theory]
    [InlineData(0.0, Label = "positive-zero")]
    [InlineData(-1.0, Label = "negative")]
    [InlineData(double.NaN, Label = "not-a-number")]
    [InlineData(double.PositiveInfinity, Label = "positive-infinity")]
    [InlineData(double.NegativeInfinity, Label = "negative-infinity")]
    public void ShouldRejectValueWhenRmsEpsilonIsNotFinitePositive(double rmsEpsilon)
    {
        // Given: A nonpositive or non-finite RMS normalization epsilon.
        ModelConfiguration Create()
        {
            return Configuration(rmsEpsilon: rmsEpsilon);
        }

        // When: Model configuration construction validates the epsilon.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(Create);

        // Then: Validation rejects and names the invalid RMS epsilon.
        Assert.Equal("rmsEpsilon", error.ParamName);
    }

    /// <summary>Verifies negative zero cannot bypass the positive epsilon requirement.</summary>
    [Fact]
    public void ShouldRejectValueWhenRmsEpsilonIsNegativeZero()
    {
        // Given: An RMS normalization epsilon encoded as negative zero.
        double rmsEpsilon = BitConverter.Int64BitsToDouble(long.MinValue);

        // When: Model configuration construction validates the epsilon.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            Configuration(rmsEpsilon: rmsEpsilon)
        );

        // Then: Validation rejects and names the negative-zero RMS epsilon.
        Assert.Equal("rmsEpsilon", error.ParamName);
    }

    /// <summary>Verifies checked master-byte arithmetic rejects an otherwise in-range graph.</summary>
    [Fact]
    public void ShouldRejectGraphWhenParameterByteCountOverflowsUnsigned64()
    {
        // Given: Maximum dimensions whose fp32 master-byte count exceeds unsigned 64-bit range.
        const int Maximum = int.MaxValue;

        // When: Model configuration construction computes the parameter inventory.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            new ModelConfiguration(
                Maximum,
                Maximum,
                intermediateWidth: 1,
                blockCount: 1,
                outputWidth: 1,
                outputBias: false,
                rmsEpsilon: 1.0E-6
            )
        );

        // Then: Validation reports master-parameter byte-count overflow.
        Assert.Null(error.ParamName);
        Assert.Contains(
            "fp32 master parameter byte count overflows unsigned 64-bit arithmetic",
            error.Message,
            StringComparison.Ordinal
        );
    }

    /// <summary>Verifies checked repeated-block multiplication refuses overflow at its source.</summary>
    [Fact]
    public void ShouldRejectGraphWhenAllBlockMatrixScalarCountOverflowsUnsigned64()
    {
        // Given: Maximum matrix dimensions whose repeated-block scalar count overflows.
        const int Maximum = int.MaxValue;

        // When: Model configuration construction computes the repeated-block inventory.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            new ModelConfiguration(
                inputWidth: 1,
                modelWidth: Maximum,
                intermediateWidth: Maximum,
                blockCount: 2,
                outputWidth: 1,
                outputBias: false,
                rmsEpsilon: 1.0E-6
            )
        );

        // Then: Validation reports all-block matrix scalar-count overflow.
        Assert.Null(error.ParamName);
        Assert.Contains(
            "all block matrix scalar count overflows unsigned 64-bit arithmetic",
            error.Message,
            StringComparison.Ordinal
        );
    }

    /// <summary>Verifies checked inventory addition refuses overflow at its source.</summary>
    [Fact]
    public void ShouldRejectGraphWhenParameterScalarCountAdditionOverflowsUnsigned64()
    {
        // Given: Maximum dimensions whose output-projection inventory addition overflows.
        const int Maximum = int.MaxValue;

        // When: Model configuration construction accumulates the parameter scalar count.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            new ModelConfiguration(
                inputWidth: Maximum,
                modelWidth: Maximum,
                intermediateWidth: Maximum,
                blockCount: 1,
                outputWidth: 10,
                outputBias: false,
                rmsEpsilon: 1.0E-6
            )
        );

        // Then: Validation reports output-projection scalar-count overflow.
        Assert.Null(error.ParamName);
        Assert.Contains(
            "parameter scalar count after output projection overflows unsigned 64-bit arithmetic",
            error.Message,
            StringComparison.Ordinal
        );
    }

    private static ModelConfiguration Configuration(int blockCount = 1, double rmsEpsilon = 1.0E-6)
    {
        return new ModelConfiguration(
            inputWidth: 2,
            modelWidth: 3,
            intermediateWidth: 4,
            blockCount: blockCount,
            outputWidth: 5,
            outputBias: false,
            rmsEpsilon: rmsEpsilon
        );
    }
}
