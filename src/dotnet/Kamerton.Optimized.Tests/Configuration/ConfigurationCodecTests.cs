using System;
using System.Text;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.TestSupport.Configuration;
using Xunit;

namespace Kamerton.Optimized.Tests.Configuration;

/// <summary>Verifies authenticated parsing and canonical serialization for dotnet_optimized.</summary>
public sealed class ConfigurationCodecTests : ConfigurationCodecSuite
{
    private const string ExpectedGraphOnlySha256 = "c6eb197efb0a609fd272cfbe0ebefea2f78ef2141226b64fb95000972b4c6023";

    internal override string GraphOnlySha256 => ExpectedGraphOnlySha256;

    internal override string BoundaryEpsilonToken => "\"rms_epsilon\":0.000001";

    internal override string ComputeSha256(byte[] payload) => ConfigurationCodec.ComputeSha256(payload);

    internal override ConfigurationCodecOutcome AdmitAndSerialize(
        byte[] payload,
        int expectedByteCount,
        string expectedSha256
    )
    {
        ConfigurationCandidate candidate = ConfigurationCodec.Parse(payload, expectedByteCount, expectedSha256);
        ConfigurationRecord configuration = ConfigurationValidator.Validate(candidate);
        return new ConfigurationCodecOutcome(
            ConfigurationCodec.Serialize(configuration),
            configuration.ModelConfiguration,
            configuration.WorkloadConfiguration,
            configuration.OptimizerConfiguration
        );
    }

    internal override ConfigurationCodecOutcome AdmitMutateAndReserialize(
        byte[] payload,
        string expectedSha256,
        Action<byte[]> mutateSource,
        Action<byte[]> mutateFirstSerialization
    )
    {
        ConfigurationCandidate candidate = ConfigurationCodec.Parse(payload, payload.Length, expectedSha256);
        mutateSource(payload);
        ConfigurationRecord configuration = ConfigurationValidator.Validate(candidate);
        byte[] firstSerialization = ConfigurationCodec.Serialize(configuration);
        mutateFirstSerialization(firstSerialization);
        return new ConfigurationCodecOutcome(
            ConfigurationCodec.Serialize(configuration),
            configuration.ModelConfiguration,
            configuration.WorkloadConfiguration,
            configuration.OptimizerConfiguration
        );
    }

    internal override void AssertCodecRejection(Action act)
    {
        Assert.Throws<ConfigurationCodecException>(act);
    }

    internal override void AssertTrainingExtras(ConfigurationCodecOutcome outcome)
    {
        OptimizerConfiguration optimizer = Assert.IsType<OptimizerConfiguration>(outcome.OptimizerConfiguration);
        Assert.Equal(0.001F, optimizer.LearningRate);
        Assert.Equal(0.9F, optimizer.BetaOne);
        Assert.Equal(0.95F, optimizer.BetaTwo);
        Assert.Equal(new WorkloadConfiguration(8, LossIdentity.MeanSquaredError), outcome.WorkloadConfiguration);
    }

    /// <summary>Verifies the parser itself refuses an extra root member before semantic validation.</summary>
    [Fact]
    public void ShouldRejectCanonicalGraphDocumentBeforeValidationWhenRootContainsUnknownMember()
    {
        // Given: a canonical graph-only document with an extra root member and independently recomputed identity.
        byte[] payload = BuildSemanticMutation("root-unknown");
        string sha256 = TestSha256(payload);

        // When: ConfigurationCodec.Parse runs directly without calling ConfigurationValidator.Validate.
        void Act()
        {
            _ = ConfigurationCodec.Parse(payload, payload.Length, sha256);
        }

        // Then: the parser fails closed on root closure before semantic validation.
        ConfigurationCodecException error = Assert.Throws<ConfigurationCodecException>(Act);
        Assert.Equal("configuration contains an unknown field.", error.Message);
    }

    internal override byte[] GraphOnlyPayload()
    {
        return Encoding.UTF8.GetBytes(
            "{\"contract_id\":\"kamerton:configuration:1.0\","
                + ExecutionJson()
                + ","
                + ModelJson()
                + ","
                + "\"optimizer_configuration\":null,\"workload_configuration\":null}"
        );
    }

    internal override byte[] TrainingPayload()
    {
        return Encoding.UTF8.GetBytes(
            "{\"contract_id\":\"kamerton:configuration:1.0\","
                + ExecutionJson()
                + ","
                + ModelJson()
                + ","
                + "\"optimizer_configuration\":{\"beta_one\":0.8999999761581421,"
                + "\"beta_two\":0.949999988079071,"
                + "\"learning_rate\":0.0010000000474974513,"
                + "\"optimizer_epsilon\":9.99999993922529e-9,"
                + "\"optimizer_variant\":\"adamw32\",\"variant_payload\":{},"
                + "\"weight_decay\":0.10000000149011612},"
                + "\"workload_configuration\":{\"batch_size\":8,\"loss_identity\":\"mean_squared_error\"}}"
        );
    }

    private static string ExecutionJson()
    {
        return "\"execution_configuration\":{\"accumulation_dtype\":\"fp32\","
            + "\"backend_id\":\"cpu_simd\",\"compute_dtype\":\"fp32\","
            + "\"configuration_id\":\"dotnet_optimized_cpu_simd_fp32\","
            + "\"device_id\":\"host_cpu\",\"engine_id\":\"dotnet_optimized\","
            + "\"master_dtype\":\"fp32\","
            + "\"materialization_permission\":\"forbid\","
            + "\"provider_id\":\"project_owned_simd\",\"storage_dtype\":\"fp32\","
            + "\"target_id\":\"cpu\"}";
    }

    private static string ModelJson()
    {
        return "\"model_configuration\":{\"block_count\":2,"
            + "\"input_width\":8,\"intermediate_width\":64,"
            + "\"model_width\":32,"
            + "\"output_bias\":false,\"output_width\":4,"
            + "\"rms_epsilon\":0.000001}";
    }
}
