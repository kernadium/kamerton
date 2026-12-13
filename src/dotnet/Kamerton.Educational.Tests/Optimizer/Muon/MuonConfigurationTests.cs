using System;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Tests.Executions;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Flat Muon configuration, without defaults or alternate field aliases.</summary>
public sealed class MuonConfigurationTests
{
    /// <summary>Flat schema admission refuses alternate rate names, missing momentum and nonempty payloads.</summary>
    /// <param name="mutation">One independent schema mutation.</param>
    [Theory]
    [InlineData("missing", Label = "missing-momentum")]
    [InlineData("alternate-rate", Label = "alternate-two-rate-name")]
    [InlineData("nested", Label = "nested-momentum")]
    [InlineData("payload", Label = "nonempty-payload")]
    public void ShouldRefuseTheConfigurationWhenMuonFieldsAreNotTheExactFlatBranch(string mutation)
    {
        // Given: complete production canonical bytes with exactly one prohibited schema change.
        AdmittedConfiguration configuration = EducationalExecutionTestContext.Configuration(
            MuonTestContext.Plan().ModelConfiguration,
            MuonTestContext.Configuration(OptimizerVariant.MuonHybrid32),
            false
        );
        string text = Encoding.UTF8.GetString(configuration.Serialize());
        string changed = mutation switch
        {
            "missing" => text.Replace("\"momentum\":0.5,", "", StringComparison.Ordinal),
            "alternate-rate" => text.Replace("\"learning_rate\":", "\"muon_learning_rate\":", StringComparison.Ordinal),
            "nested" => text.Replace("\"momentum\":0.5", "\"momentum\":{\"value\":0.5}", StringComparison.Ordinal),
            "payload" => text.Replace(
                "\"variant_payload\":{}",
                "\"variant_payload\":{\"momentum\":0.5}",
                StringComparison.Ordinal
            ),
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(changed));
        Assert.NotEqual(text, changed);
        // When: ordinary root admission checks the same canonical schema used by training.
        Assert.Throws<ConfigurationException>(() =>
            AdmittedConfiguration.Admit(bytes, bytes.Length, ConfigurationCodec.ComputeSha256(bytes))
        );
        // Then: neither defaults nor aliases nor payload nesting substitutes for the required field.
        Assert.Equal(0.5F, configuration.OptimizerConfiguration!.Momentum);
    }

    /// <summary>Both variants retain one rate and one explicit momentum field.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8")]
    public void ShouldRoundTripFlatFieldsWhenMuonConfigurationIsAdmitted(int variant)
    {
        // Given: an explicit complete Muon recipe and unchanged required empty payload.
        OptimizerConfiguration optimizer = MuonTestContext.Configuration((OptimizerVariant)variant);
        AdmittedConfiguration configuration = EducationalExecutionTestContext.Configuration(
            MuonTestContext.Plan().ModelConfiguration,
            optimizer,
            false
        );
        // When: canonical configuration bytes traverse the production parser.
        byte[] bytes = configuration.Serialize();
        AdmittedConfiguration decoded = AdmittedConfiguration.Admit(
            bytes,
            bytes.Length,
            ConfigurationCodec.ComputeSha256(bytes)
        );
        // Then: only the flat one-rate representation survives unchanged.
        Assert.Equal(optimizer, decoded.OptimizerConfiguration);
        string text = Encoding.UTF8.GetString(bytes);
        Assert.Contains("\"momentum\":0.5", text, StringComparison.Ordinal);
        Assert.DoesNotContain("muon_learning_rate", text, StringComparison.Ordinal);
        Assert.DoesNotContain("adamw_learning_rate", text, StringComparison.Ordinal);
        Assert.Contains("\"variant_payload\":{}", text, StringComparison.Ordinal);
    }

    /// <summary>Muon requires momentum and AdamW rejects the extra setting.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, null, Label = "missing-muon32")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, null, Label = "missing-muon8")]
    [InlineData((int)OptimizerVariant.MuonHybrid32, 1.0, Label = "unit-momentum")]
    [InlineData((int)OptimizerVariant.MuonHybrid32, -0.0, Label = "negative-zero")]
    [InlineData((int)OptimizerVariant.MuonHybrid32, double.NaN, Label = "nonfinite")]
    [InlineData((int)OptimizerVariant.AdamW32, 0.5, Label = "forbidden-adamw")]
    public void ShouldRefuseWithoutDefaultWhenMomentumDoesNotMatchTheVariant(int variant, double? momentum)
    {
        // Given: one absent, invalid, or forbidden momentum field.
        // When: the shared immutable configuration admits its closed branch.
        OptimizerConfigurationException error = Assert.Throws<OptimizerConfigurationException>(() =>
            new OptimizerConfiguration(
                (OptimizerVariant)variant,
                0.01,
                0.9,
                0.99,
                1e-8,
                0.1,
                new OptimizerVariantPayload(),
                momentum
            )
        );
        // Then: refusal identifies the explicit field rather than replacing it.
        Assert.Equal("momentum", error.ParamName);
    }
}
