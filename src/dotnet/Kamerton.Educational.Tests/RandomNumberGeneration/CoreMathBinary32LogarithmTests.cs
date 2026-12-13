using System;
using Kamerton.Educational.Tests.ScalarSemantics;
using Kamerton.RandomNumberGeneration;
using Xunit;

namespace Kamerton.Educational.Tests.RandomNumberGeneration;

/// <summary>Verifies the pinned CORE-MATH logarithm port against authenticated binary32 rows.</summary>
public sealed class WhenCoreMathBinary32LogarithmEvaluates : PositiveFiniteLogarithmSuite
{
    /// <inheritdoc />
    protected override float EvaluatePositiveFiniteLogarithm(float input)
    {
        return CoreMathBinary32Logarithm.Log(input);
    }

    /// <summary>Replays every non-admitted log32 fixture row against the narrowed PRNG domain.</summary>
    [Theory]
    [InlineData(0x0000_0000U, Label = "input-00000000")]
    [InlineData(0x8000_0000U, Label = "input-80000000")]
    [InlineData(0x8000_0001U, Label = "input-80000001")]
    [InlineData(0xBF80_0000U, Label = "input-bf800000")]
    [InlineData(0x7F80_0000U, Label = "input-7f800000")]
    [InlineData(0xFF80_0000U, Label = "input-ff800000")]
    [InlineData(0x7FC0_0001U, Label = "input-7fc00001")]
    public void ShouldRefuseWhenAuthenticatedRowIsOutsidePositiveFiniteDomain(uint inputBits)
    {
        // Given: An authenticated logarithm input outside the positive-finite domain.
        float input = BitConverter.UInt32BitsToSingle(inputBits);

        // When: The pinned logarithm evaluates the inadmissible input.
        RandomInputException error = Assert.Throws<RandomInputException>(() => CoreMathBinary32Logarithm.Log(input));

        // Then: Evaluation refuses the value with the positive-finite domain diagnostic.
        Assert.Equal("value", error.ParamName);
        Assert.Contains("positive finite", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Guards the exact upstream and mechanical-port identities consumed by providers.</summary>
    [Fact]
    public void ShouldExposePinnedIdentityWhenPortMetadataIsRead()
    {
        // Given: The expected upstream source and mechanical-port identities.
        const string ExpectedUpstreamRevision = "269440ffe229e3f825cb029f1ba89c8cdd7244da";
        const string ExpectedUpstreamSourceSha256 = "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067";
        const string ExpectedPortRevision = "dotnet_core_math_logf_port_v1";

        // When: The logarithm port metadata is read.
        string observedUpstreamRevision = CoreMathBinary32Logarithm.UpstreamRevision;
        string observedUpstreamSourceSha256 = CoreMathBinary32Logarithm.UpstreamSourceSha256;
        string observedPortRevision = CoreMathBinary32Logarithm.PortRevision;

        // Then: Every exposed revision and source digest matches its pinned identity.
        Assert.Equal(ExpectedUpstreamRevision, observedUpstreamRevision);
        Assert.Equal(ExpectedUpstreamSourceSha256, observedUpstreamSourceSha256);
        Assert.Equal(ExpectedPortRevision, observedPortRevision);
    }
}
