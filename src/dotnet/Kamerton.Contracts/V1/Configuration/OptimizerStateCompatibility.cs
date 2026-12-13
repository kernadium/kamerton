using System;
using System.Buffers;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1.CanonicalJson;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>The closed NAMESPACE-001/OPT-STATE-001 state-continuation projection.</summary>
internal sealed record OptimizerStateCompatibility
{
    // Contract: OPT-STATE-001 defines the maximal accepted encoding.
    internal const int MaximumByteCount = 707;
    private static readonly string[] Fields =
    [
        "projection_name",
        "model_sha256",
        "optimizer_algorithm_id",
        "optimizer_variant",
        "optimizer_state_encoding_id",
        "optimizer_state_codec_id",
        "parameter_role_assignment_id",
        "parameter_cohort_layout_id",
        "master_dtype",
        "beta_one",
        "beta_two",
        "bias_correction_freeze_reset_semantics_id",
    ];

    private static readonly string[] MuonFields = [.. Fields[..^1], "momentum", Fields[^1]];

    private OptimizerStateCompatibility(
        string modelSha256,
        OptimizerVariant optimizerVariant,
        float betaOne,
        float betaTwo,
        float? momentum = null
    )
    {
        ModelSha256 = InitializationJson.RequireSha256(modelSha256);
        _ = OptimizerVariantContract.GetId(optimizerVariant);
        RequireBeta(betaOne);
        RequireBeta(betaTwo);
        if (OptimizerVariantContract.IsMuon(optimizerVariant) != momentum.HasValue)
        {
            throw new OptimizerConfigurationException(
                "Muon compatibility requires explicit momentum.",
                nameof(momentum)
            );
        }
        if (momentum is float value)
        {
            RequireBeta(value);
        }
        OptimizerVariant = optimizerVariant;
        BetaOne = betaOne;
        BetaTwo = betaTwo;
        Momentum = momentum;
    }

    internal string ModelSha256 { get; }
    internal OptimizerVariant OptimizerVariant { get; }
    internal float BetaOne { get; }
    internal float BetaTwo { get; }
    internal float? Momentum { get; }
    private bool IsMuon => OptimizerVariantContract.IsMuon(OptimizerVariant);
    private string[] ComparisonFields => IsMuon ? MuonFields : Fields;

    internal static int MaximumFor(OptimizerVariant variant) =>
        variant switch
        {
            OptimizerVariant.MuonHybrid32 => 803,
            OptimizerVariant.MuonHybridBlockwise8Bit => 819,
            _ => MaximumByteCount,
        };

    internal static OptimizerStateCompatibility Derive(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        string masterDtype
    )
    {
        ArgumentNullException.ThrowIfNull(optimizer);
        return string.Equals(masterDtype, "fp32", StringComparison.Ordinal)
            ? new OptimizerStateCompatibility(
                ModelConfigurationIdentity.ComputeSha256(model),
                optimizer.OptimizerVariant,
                optimizer.BetaOne,
                optimizer.BetaTwo,
                optimizer.Momentum
            )
            : throw new OptimizerConfigurationException(
                "optimizer-state compatibility master_dtype must be fp32.",
                nameof(masterDtype)
            );
    }

    internal byte[] Encode()
    {
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            Write(writer);
        }

        return ProtocolJson.Canonicalize(buffer.WrittenSpan);
    }

    internal string ComputeSha256()
    {
        return Convert.ToHexStringLower(SHA256.HashData(Encode()));
    }

    internal void Write(Utf8JsonWriter writer)
    {
        writer.WriteStartObject();
        writer.WriteString("projection_name", "optimizer_state_compatibility_sha256");
        writer.WriteString("model_sha256", ModelSha256);
        writer.WriteString(
            "optimizer_algorithm_id",
            IsMuon
                ? "muon_exponential_moving_average_nesterov_newton_schulz_five_fp32_adamw_remainder_v1"
                : "adamw_with_cohort_products_v1"
        );
        writer.WriteString("optimizer_variant", OptimizerVariantContract.GetId(OptimizerVariant));
        writer.WriteString("optimizer_state_encoding_id", "optimizer_state_tensorpack_and_ledger_v1");
        writer.WriteString(
            "optimizer_state_codec_id",
            OptimizerVariant switch
            {
                OptimizerVariant.MuonHybrid32 => "muon_fp32_momentum_adamw_fp32_moments_v1",
                OptimizerVariant.MuonHybridBlockwise8Bit => "muon_cohort_linear_q8_momentum_adamw_fp32_v1",
                OptimizerVariant.AdamW32 => "fp32_moment_tensors_v1",
                _ => "dynamic_blockwise_q8_moment_tensors_v1",
            }
        );
        writer.WriteString(
            "parameter_role_assignment_id",
            IsMuon ? "residual_swiglu_mlp_muon_hybrid_parameter_roles_v1" : "residual_swiglu_mlp_parameter_roles_v1"
        );
        writer.WriteString("parameter_cohort_layout_id", "residual_swiglu_mlp_update_cohorts_v1");
        writer.WriteString("master_dtype", "fp32");
        CanonicalJsonNumbers.WriteNumber(writer, "beta_one", BetaOne);
        CanonicalJsonNumbers.WriteNumber(writer, "beta_two", BetaTwo);
        if (Momentum is float momentum)
        {
            CanonicalJsonNumbers.WriteNumber(writer, "momentum", momentum);
        }
        writer.WriteString(
            "bias_correction_freeze_reset_semantics_id",
            IsMuon ? "muon_hybrid_cohort_products_freeze_reset_v1" : "cohort_bias_correction_freeze_reset_v1"
        );
        writer.WriteEndObject();
    }

    internal static OptimizerStateCompatibility Parse(JsonElement value, string sha256)
    {
        if (
            value.ValueKind != JsonValueKind.Object
            || !value.TryGetProperty("optimizer_variant", out JsonElement variantValue)
        )
        {
            throw new OptimizerConfigurationException(
                "optimizer-state compatibility variant is required.",
                nameof(value)
            );
        }
        OptimizerVariant variant = OptimizerVariantContract.ParseId(InitializationJson.ReadString(variantValue));
        string[] fields = OptimizerVariantContract.IsMuon(variant) ? MuonFields : Fields;
        InitializationJson.RequireFields(value, fields);
        OptimizerStateCompatibility result = new(
            InitializationJson.ReadString(value.GetProperty("model_sha256")),
            variant,
            ReadBeta(value.GetProperty("beta_one")),
            ReadBeta(value.GetProperty("beta_two")),
            OptimizerVariantContract.IsMuon(variant) ? ReadBeta(value.GetProperty("momentum")) : null
        );
        using JsonDocument expected = JsonDocument.Parse(result.Encode());
        foreach (string field in fields)
        {
            if (!JsonElement.DeepEquals(value.GetProperty(field), expected.RootElement.GetProperty(field)))
            {
                throw new OptimizerConfigurationException(
                    $"optimizer-state compatibility {field} is unsupported.",
                    field
                );
            }
        }

        return
            result.Encode().Length <= MaximumFor(variant)
            && string.Equals(result.ComputeSha256(), sha256, StringComparison.Ordinal)
            ? result
            : throw new OptimizerConfigurationException(
                "optimizer-state compatibility SHA-256 mismatch.",
                nameof(sha256)
            );
    }

    internal void RequireCompatible(OptimizerStateCompatibility live)
    {
        using JsonDocument persistedDocument = JsonDocument.Parse(Encode());
        using JsonDocument liveDocument = JsonDocument.Parse(live.Encode());
        foreach (string field in ComparisonFields)
        {
            if (
                !JsonElement.DeepEquals(
                    persistedDocument.RootElement.GetProperty(field),
                    liveDocument.RootElement.GetProperty(field)
                )
            )
            {
                throw new OptimizerConfigurationException($"optimizer-state compatibility mismatch: {field}.", field);
            }
        }
    }

    private static float ReadBeta(JsonElement value)
    {
        return value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out double parsed)
            ? (float)parsed
            : throw new OptimizerConfigurationException(
                "optimizer-state compatibility beta must be a JSON number.",
                nameof(value)
            );
    }

    private static void RequireBeta(float value)
    {
        if (
            !float.IsFinite(value)
            || value is < 0.0F or >= 1.0F
            || BitConverter.SingleToInt32Bits(value) == int.MinValue
        )
        {
            throw new OptimizerConfigurationException(
                "optimizer-state compatibility beta must be binary32 in [0,1).",
                nameof(value)
            );
        }
    }
}
