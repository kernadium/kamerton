using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.Configuration;

/// <summary>Closed parsed configuration fields prior to execution-dtype and contract-id admission.</summary>
internal sealed record RawConfigurationDocument(
    string ContractId,
    ModelConfiguration ModelConfiguration,
    WorkloadConfiguration? WorkloadConfiguration,
    OptimizerConfiguration? OptimizerConfiguration,
    ExecutionConfiguration ExecutionConfiguration
);

/// <summary>Closed NAMESPACE/GRAPH/OPT semantic parser for authenticated JSON elements.</summary>
internal static class ConfigurationJsonParser
{
    private const long MaximumSafeJsonInteger = 9_007_199_254_740_991;
    private static readonly HashSet<string> TopLevelFields =
    [
        "contract_id",
        "execution_configuration",
        "model_configuration",
        "optimizer_configuration",
        "workload_configuration",
    ];
    private static readonly HashSet<string> ModelFields =
    [
        "block_count",
        "input_width",
        "intermediate_width",
        "model_width",
        "output_bias",
        "output_width",
        "rms_epsilon",
    ];
    private static readonly HashSet<string> WorkloadFields = ["batch_size", "loss_identity"];
    private static readonly HashSet<string> TrainingOptimizerFields =
    [
        "beta_one",
        "beta_two",
        "learning_rate",
        "optimizer_epsilon",
        "optimizer_variant",
        "variant_payload",
        "weight_decay",
    ];
    private static readonly HashSet<string> ExecutionFields =
    [
        "accumulation_dtype",
        "backend_id",
        "compute_dtype",
        "configuration_id",
        "device_id",
        "engine_id",
        "master_dtype",
        "materialization_permission",
        "provider_id",
        "storage_dtype",
        "target_id",
    ];

    internal static ConfigurationRecord Parse(JsonElement root)
    {
        RawConfigurationDocument raw = ParseRaw(root, allowMuon: true);
        if (!string.Equals(raw.ContractId, AdmittedConfiguration.ContractId, StringComparison.Ordinal))
        {
            throw new ConfigurationException("configuration contract_id is unsupported.");
        }

        ExecutionConfiguration execution = raw.ExecutionConfiguration;
        return new ConfigurationRecord(
            AdmittedConfiguration.ContractId,
            raw.ModelConfiguration,
            raw.WorkloadConfiguration,
            raw.OptimizerConfiguration,
            new EngineNeutralExecutionConfiguration(
                execution.EngineId,
                execution.BackendId,
                execution.ProviderId,
                execution.ConfigurationId,
                execution.TargetId,
                execution.DeviceId,
                ParseDtype(execution.MasterDtype),
                ParseDtype(execution.ComputeDtype),
                ParseDtype(execution.AccumulationDtype),
                ParseDtype(execution.StorageDtype),
                execution.MaterializationPermission
            )
        );
    }

    internal static RawConfigurationDocument ParseRaw(JsonElement root, bool allowMuon)
    {
        RequireClosed(root, TopLevelFields, "configuration");
        return new RawConfigurationDocument(
            ReadString(root, "contract_id"),
            ParseModel(root.GetProperty("model_configuration")),
            ParseWorkload(root.GetProperty("workload_configuration")),
            ParseOptimizer(root.GetProperty("optimizer_configuration"), allowMuon),
            ParseExecution(root.GetProperty("execution_configuration"))
        );
    }

    private static ModelConfiguration ParseModel(JsonElement element)
    {
        RequireClosed(element, ModelFields, "model_configuration");
        return new ModelConfiguration(
            ReadInt32(element, "input_width"),
            ReadInt32(element, "model_width"),
            ReadInt32(element, "intermediate_width"),
            ReadInt32(element, "block_count"),
            ReadInt32(element, "output_width"),
            ReadBoolean(element, "output_bias"),
            ReadNumber(element, "rms_epsilon")
        );
    }

    private static OptimizerConfiguration? ParseOptimizer(JsonElement element, bool allowMuon)
    {
        return element.ValueKind == JsonValueKind.Null ? null : ParseTrainingOptimizer(element, allowMuon);
    }

    private static WorkloadConfiguration? ParseWorkload(JsonElement element)
    {
        if (element.ValueKind == JsonValueKind.Null)
        {
            return null;
        }

        RequireClosed(element, WorkloadFields, "workload_configuration");
        LossIdentity? loss =
            element.GetProperty("loss_identity").ValueKind == JsonValueKind.Null
                ? null
                : ParseLossIdentity(ReadString(element, "loss_identity"));
        return new WorkloadConfiguration(ReadInt32(element, "batch_size"), loss);
    }

    private static OptimizerConfiguration ParseTrainingOptimizer(JsonElement element, bool allowMuon)
    {
        RequireObject(element, "training optimizer configuration");
        OptimizerVariant variant = OptimizerVariantContract.ParseId(ReadString(element, "optimizer_variant"));
        bool muon = OptimizerVariantContract.IsMuon(variant);
        if (muon && !allowMuon)
        {
            throw new ConfigurationException("optimizer_variant is unsupported.");
        }

        HashSet<string> fields = muon ? [.. TrainingOptimizerFields, "momentum"] : TrainingOptimizerFields;
        RequireClosed(element, fields, "training optimizer configuration");
        JsonElement variantPayload = element.GetProperty("variant_payload");
        if (!(variantPayload.ValueKind == JsonValueKind.Object && !variantPayload.EnumerateObject().MoveNext()))
        {
            throw new ConfigurationException("variant_payload must be the empty closed record.");
        }

        return new OptimizerConfiguration(
            variant,
            ReadNumber(element, "learning_rate"),
            ReadNumber(element, "beta_one"),
            ReadNumber(element, "beta_two"),
            ReadNumber(element, "optimizer_epsilon"),
            ReadNumber(element, "weight_decay"),
            new OptimizerVariantPayload(),
            muon ? ReadNumber(element, "momentum") : null
        );
    }

    private static ExecutionConfiguration ParseExecution(JsonElement element)
    {
        RequireClosed(element, ExecutionFields, "execution_configuration");
        return new ExecutionConfiguration(
            ReadString(element, "engine_id"),
            ReadString(element, "backend_id"),
            ReadString(element, "provider_id"),
            ReadString(element, "configuration_id"),
            ReadString(element, "target_id"),
            ReadString(element, "device_id"),
            ReadString(element, "master_dtype"),
            ReadString(element, "compute_dtype"),
            ReadString(element, "accumulation_dtype"),
            ReadString(element, "storage_dtype"),
            ReadString(element, "materialization_permission")
        );
    }

    private static void RequireClosed(JsonElement element, HashSet<string> fields, string role)
    {
        RequireObject(element, role);
        int fieldCount = 0;
        foreach (JsonProperty property in element.EnumerateObject())
        {
            fieldCount++;
            if (!fields.Contains(property.Name))
            {
                throw new ConfigurationException($"{role} contains an unknown field.");
            }
        }

        if (fieldCount != fields.Count)
        {
            throw new ConfigurationException($"{role} has a missing field.");
        }

        foreach (string field in fields)
        {
            if (!element.TryGetProperty(field, out _))
            {
                throw new ConfigurationException($"{role} has a missing field.");
            }
        }
    }

    private static void RequireObject(JsonElement element, string role)
    {
        if (element.ValueKind != JsonValueKind.Object)
        {
            throw new ConfigurationException($"{role} must be one JSON object.");
        }
    }

    private static string ReadString(JsonElement owner, string field)
    {
        return owner.TryGetProperty(field, out JsonElement element) && element.ValueKind == JsonValueKind.String
            ? element.GetString() ?? throw new ConfigurationException($"{field} must be an exact string.")
            : throw new ConfigurationException($"{field} must be an exact string.");
    }

    private static int ReadInt32(JsonElement owner, string field)
    {
        JsonElement element = owner.GetProperty(field);
        int value = default;
        bool valid =
            element.ValueKind == JsonValueKind.Number
            && IsIntegerLexeme(element.GetRawText())
            && element.TryGetInt32(out value);
        return valid ? value : throw new ConfigurationException($"{field} must be an exact signed 32-bit integer.");
    }

    private static double ReadNumber(JsonElement owner, string field)
    {
        JsonElement element = owner.GetProperty(field);
        string raw = element.GetRawText();
        double value = default;
        bool valid =
            element.ValueKind == JsonValueKind.Number
            && (!IsIntegerLexeme(raw) || IsSafeInteger(raw))
            && element.TryGetDouble(out value)
            && double.IsFinite(value);
        return valid ? value : throw new ConfigurationException($"{field} must be an exact finite JSON number.");
    }

    private static bool ReadBoolean(JsonElement owner, string field)
    {
        JsonElement element = owner.GetProperty(field);
        return element.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => throw new ConfigurationException($"{field} must be an exact boolean."),
        };
    }

    private static LossIdentity ParseLossIdentity(string value)
    {
        return value switch
        {
            "mean_squared_error" => LossIdentity.MeanSquaredError,
            "softmax_cross_entropy" => LossIdentity.SoftmaxCrossEntropy,
            _ => throw new ConfigurationException("loss_identity is outside GRAPH-001."),
        };
    }

    private static NumericDtype ParseDtype(string value)
    {
        return value switch
        {
            "fp16" => NumericDtype.Float16,
            "bf16" => NumericDtype.Bfloat16,
            "fp32" => NumericDtype.Float32,
            "fp64" => NumericDtype.Float64,
            _ => throw new ConfigurationException("execution dtype is unsupported."),
        };
    }

    private static bool IsIntegerLexeme(string value)
    {
        return value.IndexOfAny(['.', 'e', 'E']) < 0;
    }

    private static bool IsSafeInteger(string value)
    {
        return long.TryParse(value, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long integer)
            && integer is >= -MaximumSafeJsonInteger and <= MaximumSafeJsonInteger;
    }
}
