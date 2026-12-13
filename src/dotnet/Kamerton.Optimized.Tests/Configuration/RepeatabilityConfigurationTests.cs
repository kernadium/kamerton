using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Tests.Kernels;
using Xunit;

namespace Kamerton.Optimized.Tests.Configuration;

/// <summary>Checks the optimized configuration boundary admits execution means, not repeatability switches.</summary>
public sealed class WhenOptimizedExecutionHasNoMode
{
    /// <summary>Checks the production reader and writer retain a complete mode-free route.</summary>
    [Fact]
    public void ShouldRetainExplicitMeansWhenTheConfigurationIsRoundTripped()
    {
        // Given: a validated production configuration.
        ConfigurationRecord configuration = OptimizedKernelTestContext.CreateConfiguration();
        byte[] bytes = ConfigurationCodec.Serialize(configuration);

        // When: the authenticated production parser and validator read those exact bytes.
        ConfigurationRecord actual = ConfigurationValidator.Validate(
            ConfigurationCodec.Parse(bytes, bytes.Length, ConfigurationCodec.ComputeSha256(bytes))
        );

        // Then: no selector is present and the full execution tuple is unchanged.
        Assert.Equal(configuration.ExecutionConfiguration, actual.ExecutionConfiguration);
        using JsonDocument document = JsonDocument.Parse(bytes);
        Assert.False(
            document.RootElement.GetProperty("execution_configuration").TryGetProperty("execution_mode", out _)
        );
    }

    /// <summary>Checks forbidden selectors fail at the actual configuration boundary.</summary>
    /// <param name="member">The unknown execution member.</param>
    /// <param name="value">The exact selector string.</param>
    [Theory]
    [InlineData("execution_mode", "strict", Label = "strict-selector")]
    [InlineData("execution_mode", "performance", Label = "performance-selector")]
    [InlineData("repeatability", "repeatable", Label = "repeatability-selector")]
    public void ShouldRejectASelectorWhenAuthenticatingConfiguration(string member, string value)
    {
        // Given: a canonical, correctly hashed document with an additional selector.
        JsonNode node = JsonNode.Parse(ConfigurationCodec.Serialize(OptimizedKernelTestContext.CreateConfiguration()))!;
        node["execution_configuration"]![member] = value;
        byte[] bytes = Kamerton.Contracts.V1.ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(node));

        // When: the real parser authenticates and validates the closed schema.
        void Parse()
        {
            _ = ConfigurationCodec.Parse(bytes, bytes.Length, ConfigurationCodec.ComputeSha256(bytes));
        }

        // Then: correct byte authentication cannot admit a selector.
        ConfigurationCodecException error = Assert.Throws<ConfigurationCodecException>(Parse);
        Assert.Equal("execution_configuration contains an unknown field.", error.Message);
    }
}
