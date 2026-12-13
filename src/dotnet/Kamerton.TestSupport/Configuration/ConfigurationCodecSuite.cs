using System;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.TestSupport.Configuration;

/// <summary>Observed materialized configuration fields and canonical serialized bytes for one engine.</summary>
internal sealed record ConfigurationCodecOutcome(
    byte[] SerializedBytes,
    ModelConfiguration ModelConfiguration,
    WorkloadConfiguration? WorkloadConfiguration,
    OptimizerConfiguration? OptimizerConfiguration,
    string? ConfigurationSha256 = null,
    int? ByteCount = null
);

/// <summary>Shared canonical configuration admission, round-trip, and closure tests run against each engine.</summary>
public abstract class ConfigurationCodecSuite
{
    internal abstract string GraphOnlySha256 { get; }

    internal abstract string BoundaryEpsilonToken { get; }

    internal abstract byte[] GraphOnlyPayload();

    internal abstract byte[] TrainingPayload();

    internal abstract string ComputeSha256(byte[] payload);

    internal abstract ConfigurationCodecOutcome AdmitAndSerialize(
        byte[] payload,
        int expectedByteCount,
        string expectedSha256
    );

    internal abstract ConfigurationCodecOutcome AdmitMutateAndReserialize(
        byte[] payload,
        string expectedSha256,
        Action<byte[]> mutateSource,
        Action<byte[]> mutateFirstSerialization
    );

    internal abstract void AssertCodecRejection(Action act);

    internal virtual void AssertBoundaryScalarModelIdentity(ModelConfiguration model) { }

    internal virtual void AssertGraphOnlyExtras(ConfigurationCodecOutcome outcome) { }

    internal virtual void AssertTrainingExtras(ConfigurationCodecOutcome outcome) { }

    internal virtual void AssertImmutabilityExtras() { }

    /// <summary>
    /// Preserves source binary64 bits through the actual typed configuration writer at the observed binade defect.
    /// </summary>
    [Fact]
    public void ShouldPreserveBoundaryScalarWhenAuthenticatedConfigurationIsMaterializedAndSerialized()
    {
        // Given: a valid existing graph-only fixture with an independently specified exact fp32 epsilon.
        string source = Encoding
            .UTF8.GetString(GraphOnlyPayload())
            .Replace(BoundaryEpsilonToken, "\"rms_epsilon\":2.9802322387695312e-8", StringComparison.Ordinal);
        byte[] payload = Encoding.UTF8.GetBytes(source);

        // When: the actual configuration parser and typed writer round-trip the authenticated bytes.
        ConfigurationCodecOutcome outcome = AdmitAndSerialize(payload, payload.Length, ComputeSha256(payload));

        // Then: the original bits and exact retained decimal are not moved to the predecessor by a writer.
        Assert.Equal(0x3e60000000000000UL, BitConverter.DoubleToUInt64Bits(outcome.ModelConfiguration.RmsEpsilon));
        Assert.Equal(payload, outcome.SerializedBytes);
        AssertBoundaryScalarModelIdentity(outcome.ModelConfiguration);
    }

    /// <summary>Verifies exact graph-only bytes survive the complete configuration boundary.</summary>
    [Fact]
    public void ShouldRetainAbsentOptimizerWhenGraphOnlyBranchIsValid()
    {
        // Given: an independently fixed canonical graph-only configuration document.
        byte[] payload = GraphOnlyPayload();

        // When: the complete graph-only branch is admitted and serialized.
        ConfigurationCodecOutcome outcome = AdmitAndSerialize(payload, payload.Length, GraphOnlySha256);

        // Then: the branch remains optimizer-absent and round-trips at its frozen identity.
        Assert.Equal(GraphOnlySha256, ComputeSha256(payload));
        Assert.Null(outcome.OptimizerConfiguration);
        Assert.Null(outcome.WorkloadConfiguration);
        Assert.Equal(2, outcome.ModelConfiguration.BlockCount);
        Assert.Equal(payload, outcome.SerializedBytes);
        AssertGraphOnlyExtras(outcome);
    }

    /// <summary>Verifies exact training bytes and materialized optimizer values survive round-trip.</summary>
    [Fact]
    public void ShouldPreserveMaterializedValuesWhenTrainingBranchIsValid()
    {
        // Given: a canonical five-field training configuration document.
        byte[] payload = TrainingPayload();
        string sha256 = ComputeSha256(payload);

        // When: the training branch is admitted and serialized.
        ConfigurationCodecOutcome outcome = AdmitAndSerialize(payload, payload.Length, sha256);

        // Then: exact bytes and materialized optimizer values agree.
        Assert.Equal(payload, outcome.SerializedBytes);
        OptimizerConfiguration optimizer = Assert.IsType<OptimizerConfiguration>(outcome.OptimizerConfiguration);
        Assert.Equal(OptimizerVariant.AdamW32, optimizer.OptimizerVariant);
        AssertTrainingExtras(outcome);
    }

    /// <summary>Verifies authenticated bytes are copied and never exposed as mutable backing.</summary>
    [Fact]
    public void ShouldPreserveValueDigestBindingWhenCallerMutatesReturnedArrays()
    {
        // Given: one admitted configuration and an independent copy of its original bytes.
        byte[] payload = TrainingPayload();
        byte[] expected = (byte[])payload.Clone();
        string sha256 = ComputeSha256(payload);

        // When: the caller mutates both its input and one serialized result.
        ConfigurationCodecOutcome outcome = AdmitMutateAndReserialize(
            payload,
            sha256,
            static source => source[0] = (byte)'[',
            static serialized => serialized[0] = (byte)'['
        );

        // Then: a fresh serialization still binds the immutable typed value and digest.
        Assert.Equal(expected, outcome.SerializedBytes);
        AssertImmutabilityExtras();
    }

    /// <summary>Verifies count, lowercase digest form, and digest value authenticate first.</summary>
    /// <param name="mutation">The outer identity mutation to apply.</param>
    [Theory]
    [InlineData("count", Label = "byte-count")]
    [InlineData("uppercase", Label = "uppercase-digest")]
    [InlineData("digest", Label = "digest-mismatch")]
    public void ShouldRejectPayloadWhenOuterIdentityDoesNotMatch(string mutation)
    {
        // Given: one canonical payload and exactly one invalid containing-boundary fact.
        byte[] payload = GraphOnlyPayload();
        int byteCount = mutation == "count" ? payload.Length + 1 : payload.Length;
        string sha256 = mutation switch
        {
            "uppercase" => GraphOnlySha256.ToUpperInvariant(),
            "digest" => new string('0', 64),
            _ => GraphOnlySha256,
        };

        // When: admission authenticates the complete payload.
        void Act()
        {
            _ = AdmitAndSerialize(payload, byteCount, sha256);
        }

        // Then: the invalid outer identity refuses before typed values exist.
        AssertCodecRejection(Act);
    }

    /// <summary>Verifies malformed, duplicate, and noncanonical byte envelopes fail closed.</summary>
    /// <param name="mutation">The byte-level mutation to apply.</param>
    [Theory]
    [InlineData("newline", Label = "trailing-newline")]
    [InlineData("duplicate", Label = "duplicate-field")]
    [InlineData("utf8", Label = "invalid-utf8")]
    [InlineData("bom", Label = "byte-order-mark")]
    public void ShouldRejectPayloadWhenStrictCanonicalJsonIsViolated(string mutation)
    {
        // Given: bytes whose honestly recomputed identity binds one strict-JSON violation.
        byte[] payload = mutation switch
        {
            "newline" => [.. TrainingPayload(), (byte)'\n'],
            "duplicate" => DuplicateContractPayload(TrainingPayload()),
            "utf8" => [0xFF],
            "bom" => [0xEF, 0xBB, 0xBF, (byte)'{', (byte)'}'],
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };

        // When: admission reaches strict UTF-8, duplicate, and RFC 8785 checks.
        void Act()
        {
            _ = AdmitAndSerialize(payload, payload.Length, TestSha256(payload));
        }

        // Then: no syntactic configuration candidate escapes.
        AssertCodecRejection(Act);
    }

    /// <summary>Verifies every closed record rejects additional or branch-crossing fields.</summary>
    /// <param name="mutation">The semantic closure mutation to apply.</param>
    [Theory]
    [InlineData("root-unknown", Label = "unknown-root-field")]
    [InlineData("unknown", Label = "unknown-model-field")]
    [InlineData("graph-training-field", Label = "ambiguous-graph-branch")]
    [InlineData("training-missing-field", Label = "incomplete-training-branch")]
    [InlineData("training-missing-variant", Label = "missing-optimizer-discriminator")]
    [InlineData("training-null-variant", Label = "null-optimizer-discriminator")]
    [InlineData("training-nonstring-variant", Label = "nonstring-optimizer-discriminator")]
    [InlineData("misplaced-seed", Label = "seed-is-not-a-model-field")]
    [InlineData("misplaced-loss", Label = "loss-is-not-a-model-field")]
    [InlineData("misplaced-batch", Label = "batch-is-not-a-model-field")]
    [InlineData("missing-workload", Label = "workload-branch-is-required")]
    [InlineData("workload-missing-loss", Label = "nullable-loss-field-is-required")]
    [InlineData("workload-extra", Label = "workload-is-closed")]
    [InlineData("workload-zero-batch", Label = "positive-workload-batch")]
    public void ShouldRejectPayloadWhenClosedGraphOrTrainingRecordIsViolated(string mutation)
    {
        // Given: one canonicalized payload with a closed-field or branch-union violation.
        byte[] payload = BuildSemanticMutation(mutation);

        // When: admission validates exact field sets and literal null branches.
        void Act()
        {
            _ = AdmitAndSerialize(payload, payload.Length, TestSha256(payload));
        }

        // Then: the whole configuration is refused without a partial typed record.
        AssertCodecRejection(Act);
    }

    internal byte[] BuildSemanticMutation(string mutation)
    {
        byte[] baseline = mutation is "graph-training-field" or "root-unknown" ? GraphOnlyPayload() : TrainingPayload();
        JsonObject root = JsonNode.Parse(baseline)!.AsObject();
        if (mutation == "root-unknown")
        {
            root["unknown"] = 0;
        }
        else
        {
            ApplySemanticMutation(root, mutation);
        }

        return ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(root.ToJsonString()));
    }

    private static void ApplySemanticMutation(JsonObject root, string mutation)
    {
        if (TryApplyOptimizerMutation(root, mutation) || TryApplyWorkloadMutation(root, mutation))
        {
            return;
        }

        JsonObject model = root["model_configuration"]!.AsObject();
        switch (mutation)
        {
            case "unknown":
                model["unknown"] = 0;
                break;
            case "misplaced-seed":
                model["parameter_seed"] = "0x0000000000000123";
                break;
            case "misplaced-loss":
                model["loss_identity"] = "softmax_cross_entropy";
                break;
            case "misplaced-batch":
                model["batch_size"] = 4;
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }
    }

    private static bool TryApplyOptimizerMutation(JsonObject root, string mutation)
    {
        switch (mutation)
        {
            case "graph-training-field":
                root["optimizer_configuration"] = new JsonObject
                {
                    ["configuration_kind"] = "graph_only_configuration",
                };
                return true;
            case "training-missing-field":
                _ = root["optimizer_configuration"]!.AsObject().Remove("beta_one");
                return true;
            case "training-missing-variant":
                _ = root["optimizer_configuration"]!.AsObject().Remove("optimizer_variant");
                return true;
            case "training-null-variant":
                root["optimizer_configuration"]!.AsObject()["optimizer_variant"] = null;
                return true;
            case "training-nonstring-variant":
                root["optimizer_configuration"]!.AsObject()["optimizer_variant"] = false;
                return true;
            default:
                return false;
        }
    }

    private static bool TryApplyWorkloadMutation(JsonObject root, string mutation)
    {
        switch (mutation)
        {
            case "missing-workload":
                _ = root.Remove("workload_configuration");
                return true;
            case "workload-missing-loss":
                _ = root["workload_configuration"]!.AsObject().Remove("loss_identity");
                return true;
            case "workload-extra":
                root["workload_configuration"]!.AsObject()["extra"] = 0;
                return true;
            case "workload-zero-batch":
                root["workload_configuration"]!.AsObject()["batch_size"] = 0;
                return true;
            default:
                return false;
        }
    }

    private static byte[] DuplicateContractPayload(byte[] source)
    {
        string text = Encoding.UTF8.GetString(source);
        return Encoding.UTF8.GetBytes(
            text.Replace(
                "{\"contract_id\":",
                "{\"contract_id\":\"kamerton:configuration:1.0\",\"contract_id\":",
                StringComparison.Ordinal
            )
        );
    }

    internal static string TestSha256(byte[] payload)
    {
        return Convert.ToHexStringLower(SHA256.HashData(payload));
    }
}
