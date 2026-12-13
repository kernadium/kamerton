using System;
using System.Buffers;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.CanonicalJson;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.Configuration;

/// <summary>Authenticates, validates, and serializes the complete NAMESPACE-001 record.</summary>
internal static class ConfigurationCodec
{
    internal static ConfigurationRecord ParseAndValidate(byte[] payload, int expectedByteCount, string expectedSha256)
    {
        Authenticate(payload, expectedByteCount, expectedSha256);
        try
        {
            byte[] canonical = ProtocolJson.Canonicalize(payload);
            if (!canonical.AsSpan().SequenceEqual(payload))
            {
                throw new ConfigurationException("Configuration bytes must be canonical RFC 8785 JSON.");
            }

            using JsonDocument document = JsonDocument.Parse(payload);
            ConfigurationRecord record = ConfigurationJsonParser.Parse(document.RootElement);
            return Serialize(record).AsSpan().SequenceEqual(payload)
                ? record
                : throw new ConfigurationException("Configuration bytes do not match materialized typed values.");
        }
        catch (ConfigurationException)
        {
            throw;
        }
        catch (Exception error) when (error is JsonException or ArgumentException or OverflowException)
        {
            throw new ConfigurationException("Configuration JSON or values are invalid.", error);
        }
    }

    internal static byte[] Serialize(ConfigurationRecord value)
    {
        ConfigurationRecord snapshot = Revalidate(value);
        return WriteCanonical(
            snapshot.ContractId,
            ToExecutionConfiguration(snapshot.ExecutionConfiguration),
            snapshot.ModelConfiguration,
            snapshot.WorkloadConfiguration,
            snapshot.OptimizerConfiguration
        );
    }

    internal static byte[] WriteCanonical(
        string contractId,
        ExecutionConfiguration execution,
        ModelConfiguration model,
        WorkloadConfiguration? workload,
        OptimizerConfiguration? optimizer
    )
    {
        ArgumentNullException.ThrowIfNull(contractId);
        ArgumentNullException.ThrowIfNull(execution);
        ArgumentNullException.ThrowIfNull(model);
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            writer.WriteStartObject();
            writer.WriteString("contract_id", contractId);
            WriteExecution(writer, execution);
            WriteModel(writer, model);
            WriteWorkload(writer, workload);
            WriteOptimizer(writer, optimizer);
            writer.WriteEndObject();
        }

        byte[] canonical = ProtocolJson.Canonicalize(buffer.WrittenSpan);
        bool forbiddenEnvelope =
            canonical.Length >= 3 && canonical[0] == 0xEF && canonical[1] == 0xBB && canonical[2] == 0xBF
            || canonical.Length > 0 && canonical[^1] == (byte)'\n';
        return forbiddenEnvelope
            ? throw new ConfigurationException("Canonical configuration has a forbidden envelope.")
            : canonical;
    }

    internal static string ComputeSha256(ReadOnlySpan<byte> canonicalConfigurationBytes)
    {
        return Convert.ToHexStringLower(SHA256.HashData(canonicalConfigurationBytes));
    }

    private static void Authenticate(byte[] payload, int expectedByteCount, string expectedSha256)
    {
        ArgumentNullException.ThrowIfNull(payload);
        if (expectedByteCount < 0)
        {
            throw new ConfigurationException("expectedByteCount must be nonnegative.");
        }

        if (!HexDigestFormat.IsLowerSha256(expectedSha256))
        {
            throw new ConfigurationException("expectedSha256 must be a lowercase SHA-256.");
        }

        if (payload.Length != expectedByteCount)
        {
            throw new ConfigurationException("Configuration byte count mismatch.");
        }

        byte[] expectedDigest = Convert.FromHexString(expectedSha256);
        byte[] observedDigest = SHA256.HashData(payload);
        if (!CryptographicOperations.FixedTimeEquals(observedDigest, expectedDigest))
        {
            throw new ConfigurationException("Configuration SHA-256 mismatch.");
        }
    }

    private static ConfigurationRecord Revalidate(ConfigurationRecord value)
    {
        ArgumentNullException.ThrowIfNull(value);
        if (
            !string.Equals(value.ContractId, AdmittedConfiguration.ContractId, StringComparison.Ordinal)
            || value.ModelConfiguration is null
            || value.ExecutionConfiguration is null
        )
        {
            throw new ConfigurationException("Configuration record is incomplete or unsupported.");
        }

        ModelConfiguration model = RevalidateModel(value.ModelConfiguration);
        OptimizerConfiguration? optimizer = value.OptimizerConfiguration is null
            ? null
            : RevalidateOptimizer(value.OptimizerConfiguration);
        EngineNeutralExecutionConfiguration execution = RevalidateExecution(value.ExecutionConfiguration);
        WorkloadConfiguration? workload = value.WorkloadConfiguration is null
            ? null
            : new WorkloadConfiguration(
                value.WorkloadConfiguration.BatchSize,
                value.WorkloadConfiguration.LossIdentity
            );
        return new ConfigurationRecord(AdmittedConfiguration.ContractId, model, workload, optimizer, execution);
    }

    private static ModelConfiguration RevalidateModel(ModelConfiguration value)
    {
        return new ModelConfiguration(
            value.InputWidth,
            value.ModelWidth,
            value.IntermediateWidth,
            value.BlockCount,
            value.OutputWidth,
            value.OutputBias,
            value.RmsEpsilon
        );
    }

    private static OptimizerConfiguration RevalidateOptimizer(OptimizerConfiguration value)
    {
        return new OptimizerConfiguration(
            value.OptimizerVariant,
            value.LearningRate,
            value.BetaOne,
            value.BetaTwo,
            value.OptimizerEpsilon,
            value.WeightDecay,
            new OptimizerVariantPayload(),
            value.Momentum
        );
    }

    private static EngineNeutralExecutionConfiguration RevalidateExecution(EngineNeutralExecutionConfiguration value)
    {
        return new EngineNeutralExecutionConfiguration(
            value.EngineId,
            value.BackendId,
            value.ProviderId,
            value.ConfigurationId,
            value.TargetId,
            value.DeviceId,
            value.MasterDtype,
            value.ComputeDtype,
            value.AccumulationDtype,
            value.StorageDtype,
            value.MaterializationPermission
        );
    }

    private static ExecutionConfiguration ToExecutionConfiguration(EngineNeutralExecutionConfiguration value)
    {
        return new ExecutionConfiguration(
            value.EngineId,
            value.BackendId,
            value.ProviderId,
            value.ConfigurationId,
            value.TargetId,
            value.DeviceId,
            ExecutionValueContract.GetId(value.MasterDtype),
            ExecutionValueContract.GetId(value.ComputeDtype),
            ExecutionValueContract.GetId(value.AccumulationDtype),
            ExecutionValueContract.GetId(value.StorageDtype),
            value.MaterializationPermission
        );
    }

    private static void WriteExecution(Utf8JsonWriter writer, ExecutionConfiguration value)
    {
        writer.WritePropertyName("execution_configuration");
        writer.WriteStartObject();
        writer.WriteString("accumulation_dtype", value.AccumulationDtype);
        writer.WriteString("backend_id", value.BackendId);
        writer.WriteString("compute_dtype", value.ComputeDtype);
        writer.WriteString("configuration_id", value.ConfigurationId);
        writer.WriteString("device_id", value.DeviceId);
        writer.WriteString("engine_id", value.EngineId);
        writer.WriteString("master_dtype", value.MasterDtype);
        writer.WriteString("materialization_permission", value.MaterializationPermission);
        writer.WriteString("provider_id", value.ProviderId);
        writer.WriteString("storage_dtype", value.StorageDtype);
        writer.WriteString("target_id", value.TargetId);
        writer.WriteEndObject();
    }

    private static void WriteModel(Utf8JsonWriter writer, ModelConfiguration value)
    {
        writer.WritePropertyName("model_configuration");
        writer.WriteStartObject();
        writer.WriteNumber("block_count", value.BlockCount);
        writer.WriteNumber("input_width", value.InputWidth);
        writer.WriteNumber("intermediate_width", value.IntermediateWidth);
        writer.WriteNumber("model_width", value.ModelWidth);
        writer.WriteBoolean("output_bias", value.OutputBias);
        writer.WriteNumber("output_width", value.OutputWidth);
        CanonicalJsonNumbers.WriteNumber(writer, "rms_epsilon", value.RmsEpsilon);
        writer.WriteEndObject();
    }

    private static void WriteOptimizer(Utf8JsonWriter writer, OptimizerConfiguration? value)
    {
        writer.WritePropertyName("optimizer_configuration");
        if (value is null)
        {
            writer.WriteNullValue();
            return;
        }

        writer.WriteStartObject();
        CanonicalJsonNumbers.WriteNumber(writer, "beta_one", value.BetaOne);
        CanonicalJsonNumbers.WriteNumber(writer, "beta_two", value.BetaTwo);
        CanonicalJsonNumbers.WriteNumber(writer, "learning_rate", value.LearningRate);
        if (value.Momentum is float momentum)
        {
            CanonicalJsonNumbers.WriteNumber(writer, "momentum", momentum);
        }
        CanonicalJsonNumbers.WriteNumber(writer, "optimizer_epsilon", value.OptimizerEpsilon);
        writer.WriteString("optimizer_variant", OptimizerVariantContract.GetId(value.OptimizerVariant));
        writer.WriteStartObject("variant_payload");
        writer.WriteEndObject();
        CanonicalJsonNumbers.WriteNumber(writer, "weight_decay", value.WeightDecay);
        writer.WriteEndObject();
    }

    private static void WriteWorkload(Utf8JsonWriter writer, WorkloadConfiguration? value)
    {
        writer.WritePropertyName("workload_configuration");
        if (value is null)
        {
            writer.WriteNullValue();
            return;
        }

        writer.WriteStartObject();
        writer.WriteNumber("batch_size", value.BatchSize);
        writer.WriteString(
            "loss_identity",
            value.LossIdentity is null ? null : LossIdentityContract.GetId(value.LossIdentity.Value)
        );
        writer.WriteEndObject();
    }
}
