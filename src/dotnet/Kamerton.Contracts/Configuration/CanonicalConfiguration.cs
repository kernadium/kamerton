using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.Configuration;

/// <summary>Closed numeric dtypes admitted by NUMERICS-001.</summary>
internal enum NumericDtype
{
    Float16,
    Bfloat16,
    Float32,
    Float64,
}

/// <summary>Maps engine-neutral execution enums to their exact wire identifiers.</summary>
internal static class ExecutionValueContract
{
    internal static string GetId(NumericDtype dtype)
    {
        return dtype switch
        {
            NumericDtype.Float16 => "fp16",
            NumericDtype.Bfloat16 => "bf16",
            NumericDtype.Float32 => "fp32",
            NumericDtype.Float64 => "fp64",
            _ => throw new ConfigurationException("execution dtype is unsupported."),
        };
    }
}

/// <summary>Immutable engine-neutral execution identity from NAMESPACE-001.</summary>
internal sealed record class EngineNeutralExecutionConfiguration
{
    internal EngineNeutralExecutionConfiguration(
        string engineId,
        string backendId,
        string providerId,
        string configurationId,
        string targetId,
        string deviceId,
        NumericDtype masterDtype,
        NumericDtype computeDtype,
        NumericDtype accumulationDtype,
        NumericDtype storageDtype,
        string materializationPermission
    )
    {
        foreach (
            (string role, string value) in IdentifierFields(
                engineId,
                backendId,
                providerId,
                configurationId,
                targetId,
                deviceId,
                materializationPermission
            )
        )
        {
            RequireIdentifier(value, role);
        }

        ValidateDtypes(masterDtype, computeDtype, accumulationDtype, storageDtype);
        EngineId = engineId;
        BackendId = backendId;
        ProviderId = providerId;
        ConfigurationId = configurationId;
        TargetId = targetId;
        DeviceId = deviceId;
        MasterDtype = masterDtype;
        ComputeDtype = computeDtype;
        AccumulationDtype = accumulationDtype;
        StorageDtype = storageDtype;
        MaterializationPermission = materializationPermission;
    }

    internal string EngineId { get; }
    internal string BackendId { get; }
    internal string ProviderId { get; }
    internal string ConfigurationId { get; }
    internal string TargetId { get; }
    internal string DeviceId { get; }
    internal NumericDtype MasterDtype { get; }
    internal NumericDtype ComputeDtype { get; }
    internal NumericDtype AccumulationDtype { get; }
    internal NumericDtype StorageDtype { get; }
    internal string MaterializationPermission { get; }

    private static IEnumerable<(string Role, string Value)> IdentifierFields(
        string engineId,
        string backendId,
        string providerId,
        string configurationId,
        string targetId,
        string deviceId,
        string materializationPermission
    )
    {
        yield return ("engine_id", engineId);
        yield return ("backend_id", backendId);
        yield return ("provider_id", providerId);
        yield return ("configuration_id", configurationId);
        yield return ("target_id", targetId);
        yield return ("device_id", deviceId);
        yield return ("materialization_permission", materializationPermission);
    }

    private static void ValidateDtypes(
        NumericDtype masterDtype,
        NumericDtype computeDtype,
        NumericDtype accumulationDtype,
        NumericDtype storageDtype
    )
    {
        _ = ExecutionValueContract.GetId(masterDtype);
        _ = ExecutionValueContract.GetId(computeDtype);
        _ = ExecutionValueContract.GetId(accumulationDtype);
        _ = ExecutionValueContract.GetId(storageDtype);
        if (masterDtype != NumericDtype.Float32)
        {
            throw new ConfigurationException("master_dtype must be fp32.");
        }

        if (computeDtype == NumericDtype.Float64 || storageDtype == NumericDtype.Float64)
        {
            throw new ConfigurationException("compute and storage dtype cannot be fp64.");
        }

        if (accumulationDtype is not (NumericDtype.Float32 or NumericDtype.Float64))
        {
            throw new ConfigurationException("accumulation_dtype must be fp32 or fp64.");
        }
    }

    private static void RequireIdentifier(string value, string role)
    {
        if (string.IsNullOrEmpty(value) || !IsLowerAscii(value[0]))
        {
            throw new ConfigurationException($"{role} must be a registered ASCII identifier.");
        }

        bool followsSeparator = false;
        for (int index = 1; index < value.Length; index++)
        {
            char character = value[index];
            followsSeparator = !IsIdentifierCharacter(character) && RequireSeparator(character, followsSeparator, role);
        }

        if (followsSeparator)
        {
            throw new ConfigurationException($"{role} must be a registered ASCII identifier.");
        }
    }

    private static bool IsIdentifierCharacter(char value)
    {
        return IsLowerAscii(value) || value is >= '0' and <= '9' or '_';
    }

    private static bool RequireSeparator(char value, bool followsSeparator, string role)
    {
        return ((value is '.' or '-') && !followsSeparator) || ThrowInvalidIdentifier(role);
    }

    private static bool ThrowInvalidIdentifier(string role)
    {
        throw new ConfigurationException($"{role} must be a registered ASCII identifier.");
    }

    private static bool IsLowerAscii(char value)
    {
        return value is >= 'a' and <= 'z';
    }
}

/// <summary>One immutable closed graph-only or training configuration record.</summary>
internal sealed record ConfigurationRecord(
    string ContractId,
    ModelConfiguration ModelConfiguration,
    WorkloadConfiguration? WorkloadConfiguration,
    OptimizerConfiguration? OptimizerConfiguration,
    EngineNeutralExecutionConfiguration ExecutionConfiguration
);

/// <summary>
/// Authenticated configuration whose typed values and identity can only be produced together.
/// </summary>
internal sealed class AdmittedConfiguration : IAdmittedConfiguration
{
    private readonly byte[] canonicalBytes;
    private readonly ConfigurationRecord record;

    private AdmittedConfiguration(ConfigurationRecord record, byte[] canonicalBytes, string configurationSha256)
    {
        this.record = record;
        this.canonicalBytes = (byte[])canonicalBytes.Clone();
        ConfigurationSha256 = configurationSha256;
    }

    internal const string ContractId = "kamerton:configuration:1.0";
    internal int ByteCount => canonicalBytes.Length;
    public string ConfigurationSha256 { get; }
    public ModelConfiguration ModelConfiguration => record.ModelConfiguration;
    public WorkloadConfiguration? WorkloadConfiguration => record.WorkloadConfiguration;
    public OptimizerConfiguration? OptimizerConfiguration => record.OptimizerConfiguration;
    internal EngineNeutralExecutionConfiguration ExecutionConfiguration => record.ExecutionConfiguration;

    internal static AdmittedConfiguration Admit(byte[] payload, int expectedByteCount, string expectedSha256)
    {
        ArgumentNullException.ThrowIfNull(payload);
        byte[] snapshot = (byte[])payload.Clone();
        ConfigurationRecord record = ConfigurationCodec.ParseAndValidate(snapshot, expectedByteCount, expectedSha256);
        string authenticatedSha256 = ConfigurationCodec.ComputeSha256(snapshot);
        return new AdmittedConfiguration(record, snapshot, authenticatedSha256);
    }

    internal byte[] Serialize()
    {
        byte[] serialized = ConfigurationCodec.Serialize(record);
        return serialized.AsSpan().SequenceEqual(canonicalBytes)
            ? serialized
            : throw new ConfigurationException("Configuration typed values no longer reproduce authenticated bytes.");
    }
}

/// <summary>Raised when configuration authentication, syntax, or semantics fail closed.</summary>
internal sealed class ConfigurationException : ArgumentException
{
    internal ConfigurationException(string message, Exception? innerException = null)
        : base(message, innerException) { }
}
