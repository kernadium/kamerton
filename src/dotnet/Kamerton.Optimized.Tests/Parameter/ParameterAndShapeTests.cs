using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Optimized.Tests.Parameter;

/// <summary>Verifies shared parameter-name and tensor-shape value contracts.</summary>
public sealed class ParameterAndShapeTests
{
    /// <summary>Verifies the exact accepted GRAPH-001 parameter-name grammar.</summary>
    [Theory]
    [InlineData("input_projection.weight", Label = "input_projection")]
    [InlineData("blocks.00000000.normalization_scale", Label = "block_normalization")]
    [InlineData("blocks.99999999.gate_projection.weight", Label = "last_block_gate")]
    [InlineData("final_normalization.normalization_scale", Label = "final_normalization")]
    [InlineData("output_projection.bias", Label = "output_bias")]
    public void ShouldPreserveCanonicalNameWhenGrammarAcceptsIt(string canonicalName)
    {
        // Given: a name from the closed GRAPH-001 parameter grammar.

        // When: a parameter-name value is constructed.
        ParameterName parameterName = new(canonicalName);

        // Then: its exact spelling and value semantics are preserved.
        Assert.Equal(canonicalName, parameterName.CanonicalName);
        Assert.Equal(parameterName, new ParameterName(canonicalName));
    }

    /// <summary>Verifies noncanonical parameter names are never normalized or aliased.</summary>
    [Theory]
    [InlineData("blocks.0.up_projection.weight", Label = "short_block_ordinal")]
    [InlineData("blocks.000000000.up_projection.weight", Label = "long_block_ordinal")]
    [InlineData("blocks.00000000.unknown", Label = "unknown_block_role")]
    [InlineData("input_projection.bias", Label = "forbidden_input_bias")]
    [InlineData("Output_projection.weight", Label = "noncanonical_case")]
    public void ShouldRejectNameWhenGrammarDoesNotAcceptIt(string canonicalName)
    {
        // Given: a name outside the closed GRAPH-001 parameter grammar.

        // When: a parameter-name value is constructed.
        void Act()
        {
            _ = new ParameterName(canonicalName);
        }

        // Then: it is rejected rather than normalized or aliased.
        Assert.Throws<ModelConfigurationException>(Act);
    }

    /// <summary>Verifies TensorShape owns its dimension storage.</summary>
    [Fact]
    public void ShouldOwnDimensionsWhenSourceArrayChanges()
    {
        // Given: a mutable source array and its expected immutable shape value.
        ulong[] source = [2, 3];
        TensorShape shape = new(source);

        // When: the caller mutates the source after construction.
        source[0] = 99;

        // Then: shape identity and checked count remain unchanged.
        Assert.Equal(new TensorShape([2, 3]), shape);
        Assert.Equal(6UL, shape.ElementCount);
        Assert.Equal(2UL, shape[0]);
    }

    /// <summary>Verifies TensorShape uses checked element-count arithmetic.</summary>
    [Fact]
    public void ShouldRejectElementCountOverflowWhenConstructingShape()
    {
        // Given: valid positive dimensions whose product exceeds u64.

        // When: the shared TensorShape contract computes its element count.
        static void Act()
        {
            _ = new TensorShape([ulong.MaxValue, 2]);
        }

        // Then: checked arithmetic rejects the shape.
        Assert.Throws<OverflowException>(Act);
    }
}
