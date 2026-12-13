using System;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.TestSupport.Configuration;
using Xunit;

namespace Kamerton.Educational.Tests.Configuration;

/// <summary>Verifies complete canonical configuration identities and both closed branches.</summary>
public sealed class WhenCanonicalConfigurationIsAdmitted : ConfigurationCodecSuite
{
    private EngineNeutralExecutionConfiguration? lastTrainingExecution;

    internal override string GraphOnlySha256 => ConfigurationCodecTestData.GraphOnlySha256;

    internal override string BoundaryEpsilonToken => "\"rms_epsilon\":9.5367431640625e-7";

    internal override byte[] GraphOnlyPayload() => ConfigurationCodecTestData.GraphOnlyPayload();

    internal override byte[] TrainingPayload() => ConfigurationCodecTestData.TrainingPayload();

    internal override string ComputeSha256(byte[] payload) => ConfigurationCodec.ComputeSha256(payload);

    internal override ConfigurationCodecOutcome AdmitAndSerialize(
        byte[] payload,
        int expectedByteCount,
        string expectedSha256
    )
    {
        AdmittedConfiguration admitted = AdmittedConfiguration.Admit(payload, expectedByteCount, expectedSha256);
        lastTrainingExecution = admitted.ExecutionConfiguration;
        return new ConfigurationCodecOutcome(
            admitted.Serialize(),
            admitted.ModelConfiguration,
            admitted.WorkloadConfiguration,
            admitted.OptimizerConfiguration,
            admitted.ConfigurationSha256,
            admitted.ByteCount
        );
    }

    internal override ConfigurationCodecOutcome AdmitMutateAndReserialize(
        byte[] payload,
        string expectedSha256,
        Action<byte[]> mutateSource,
        Action<byte[]> mutateFirstSerialization
    )
    {
        AdmittedConfiguration admitted = AdmittedConfiguration.Admit(payload, payload.Length, expectedSha256);
        mutateSource(payload);
        byte[] firstSerialization = admitted.Serialize();
        mutateFirstSerialization(firstSerialization);
        Assert.Equal(expectedSha256, admitted.ConfigurationSha256);
        return new ConfigurationCodecOutcome(
            admitted.Serialize(),
            admitted.ModelConfiguration,
            admitted.WorkloadConfiguration,
            admitted.OptimizerConfiguration,
            admitted.ConfigurationSha256,
            admitted.ByteCount
        );
    }

    internal override void AssertCodecRejection(Action act)
    {
        Assert.Throws<ConfigurationException>(act);
    }

    internal override void AssertBoundaryScalarModelIdentity(ModelConfiguration model)
    {
        // The existing model-only identity must preserve the same typed scalar before its canonical hash.
        byte[] projection = Encoding.UTF8.GetBytes(
            "{\"block_count\":2,\"input_width\":8,\"intermediate_width\":11,"
                + "\"model_graph_semantics_id\":\"residual_swiglu_mlp_v1\",\"model_width\":8,"
                + "\"output_bias\":false,\"output_width\":7,\"projection_name\":\"model_sha256\","
                + "\"rms_epsilon\":2.9802322387695312e-8}"
        );
        Assert.Equal(
            Convert.ToHexStringLower(SHA256.HashData(projection)),
            ModelConfigurationIdentity.ComputeSha256(model)
        );
    }

    internal override void AssertGraphOnlyExtras(ConfigurationCodecOutcome outcome)
    {
        Assert.Equal(ConfigurationCodecTestData.GraphOnlyByteCount, outcome.ByteCount);
        Assert.Equal(ConfigurationCodecTestData.GraphOnlySha256, outcome.ConfigurationSha256);
    }

    internal override void AssertTrainingExtras(ConfigurationCodecOutcome outcome)
    {
        Assert.Equal(ConfigurationCodecTestData.TrainingByteCount, outcome.ByteCount);
        Assert.Equal(ConfigurationCodecTestData.TrainingSha256, outcome.ConfigurationSha256);
        Assert.Equal(8, outcome.ModelConfiguration.ModelWidth);
        Assert.Equal(new WorkloadConfiguration(4, LossIdentity.SoftmaxCrossEntropy), outcome.WorkloadConfiguration);
        OptimizerConfiguration optimizer = Assert.IsType<OptimizerConfiguration>(outcome.OptimizerConfiguration);
        Assert.Equal(unchecked((int)0x3C23D70A), BitConverter.SingleToInt32Bits(optimizer.LearningRate));
        Assert.Equal("case1a_bf16", lastTrainingExecution!.ConfigurationId);
        Assert.Equal(NumericDtype.Float64, lastTrainingExecution.AccumulationDtype);
    }

    internal override void AssertImmutabilityExtras()
    {
        ConstructorInfo constructor = Assert.Single(
            typeof(AdmittedConfiguration).GetConstructors(BindingFlags.Instance | BindingFlags.NonPublic)
        );
        Assert.True(constructor.IsPrivate);
    }

    /// <summary>Verifies the family-shared standards mechanism independently.</summary>
    [Fact]
    public void ShouldMatchPublishedVectorWhenRfc8785RouteIsFalsified()
    {
        // Given: The RFC 8785 section 3.2.2 example in noncanonical member order.
        byte[] source = Encoding.UTF8.GetBytes(
            "{\"numbers\":[333333333.33333329,1e30,4.50,2e-3,1e-27],"
                + "\"string\":\"€$\\u000f\\nA'B\\\"\\\\\\\"/\",\"literals\":[null,true,false]}"
        );

        // When: The family-shared RFC 8785 mechanism canonicalizes the value.
        byte[] observed = ProtocolJson.Canonicalize(source);

        // Then: The exact independent published vector is reproduced.
        Assert.Equal(
            Encoding.UTF8.GetBytes(
                "{\"literals\":[null,true,false],\"numbers\":[333333333.3333333,1e+30,4.5,"
                    + "0.002,1e-27],\"string\":\"€$\\u000f\\nA'B\\\"\\\\\\\"/\"}"
            ),
            observed
        );
    }
}

internal static class ConfigurationCodecTestData
{
    internal const int TrainingByteCount = 834;
    internal const string TrainingSha256 = "2a57f098542976304cef4febc2c941bb74475be48126605f6f49007622ea95e5";
    internal const int GraphOnlyByteCount = 562;
    internal const string GraphOnlySha256 = "760e4aa329c0ac1bbb89d3cdb5a3faa2b4a1490a7cb32ca4bfeff7ac153733f6";

    private const string Execution =
        "\"execution_configuration\":{\"accumulation_dtype\":\"fp64\",\"backend_id\":\"none\","
        + "\"compute_dtype\":\"bf16\",\"configuration_id\":\"case1a_bf16\",\"device_id\":\"none\","
        + "\"engine_id\":\"none\",\"master_dtype\":\"fp32\","
        + "\"materialization_permission\":\"none\",\"provider_id\":\"none\",\"storage_dtype\":\"bf16\","
        + "\"target_id\":\"none\"}";
    private const string Model =
        "\"model_configuration\":{\"block_count\":2,\"input_width\":8,"
        + "\"intermediate_width\":11,\"model_width\":8,"
        + "\"output_bias\":false,\"output_width\":7,"
        + "\"rms_epsilon\":9.5367431640625e-7}";
    private const string TrainingOptimizer =
        "\"optimizer_configuration\":{\"beta_one\":0.8999999761581421,"
        + "\"beta_two\":0.9990000128746033,"
        + "\"learning_rate\":0.009999999776482582,\"optimizer_epsilon\":9.99999993922529e-9,"
        + "\"optimizer_variant\":\"adamw32\",\"variant_payload\":{},"
        + "\"weight_decay\":0.10000000149011612}";
    private const string GraphOnlyOptimizer = "\"optimizer_configuration\":null";
    private const string TrainingWorkload =
        "\"workload_configuration\":{\"batch_size\":4,\"loss_identity\":\"softmax_cross_entropy\"}";

    internal static byte[] TrainingPayload()
    {
        return Payload(TrainingOptimizer, TrainingWorkload);
    }

    internal static byte[] GraphOnlyPayload()
    {
        return Payload(GraphOnlyOptimizer, "\"workload_configuration\":null");
    }

    private static byte[] Payload(string optimizer, string workload)
    {
        return Encoding.UTF8.GetBytes(
            "{\"contract_id\":\"kamerton:configuration:1.0\","
                + Execution
                + ","
                + Model
                + ","
                + optimizer
                + ","
                + workload
                + "}"
        );
    }
}
