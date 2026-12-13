using System;
using System.Globalization;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Immutable ordinary non-golden initialization lineage.</summary>
public sealed record class InitializationRecord
{
    /// <summary>Current ordinary initialization contract identity.</summary>
    public const string ContractId = "kamerton:initialization:1.0";

    /// <summary>Selected initializer algorithm identity.</summary>
    public const string InitializerAlgorithmId = "h_fanin_d1_v1";

    internal InitializationRecord(
        string modelSha256,
        string parameterSeed,
        ConsumedVersions consumedVersions,
        ArtifactReference parameterTensorPack,
        string parameterGenerationId,
        ArtifactReference? initialStateTensorPack
    )
    {
        ModelSha256 = InitializationJson.RequireSha256(modelSha256);
        ParameterSeed = RequireSeed(parameterSeed);
        consumedVersions.RequireExact(ConsumedVersions.InitializationRecord());
        Versions = consumedVersions;
        InitializerAlgorithm = InitializerAlgorithmId;
        ParameterTensorPack = SnapshotTensorPack(parameterTensorPack, "initial_parameters");
        ParameterGenerationId = InitializationJson.RequireSha256(parameterGenerationId);
        InitialStateTensorPackOrNull = initialStateTensorPack is null
            ? null
            : SnapshotTensorPack(initialStateTensorPack, "initial_optimizer_state_tensorpack");
    }

    /// <summary>Gets the exact model-only identity.</summary>
    public string ModelSha256 { get; }

    /// <summary>Gets the authenticated seed as fixed lowercase hexadecimal text.</summary>
    public string ParameterSeed { get; }

    /// <summary>Gets the exact semantic record meanings.</summary>
    public ConsumedVersions Versions { get; }

    /// <summary>Gets the selected initializer algorithm identity.</summary>
    public string InitializerAlgorithm { get; }

    /// <summary>Gets the exact initialized-parameter TensorPack reference.</summary>
    public ArtifactReference ParameterTensorPack { get; }

    /// <summary>Gets the exact initialized parameter-generation identity.</summary>
    public string ParameterGenerationId { get; }

    /// <summary>
    /// Gets the exact initial optimizer-state TensorPack reference, or null for graph-only initialization.
    /// </summary>
    public ArtifactReference? InitialStateTensorPackOrNull { get; }

    /// <summary>
    /// Builds lineage only after its parameter and optional state TensorPacks have authenticated identities.
    /// </summary>
    public static InitializationRecord Create(
        ModelConfiguration modelConfiguration,
        AuthenticatedInitializationInput initializationInput,
        ArtifactReference parameterTensorPack,
        string parameterGenerationId,
        ArtifactReference? initialStateTensorPackOrNull
    )
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        ArgumentNullException.ThrowIfNull(initializationInput);
        return new InitializationRecord(
            ModelConfigurationIdentity.ComputeSha256(modelConfiguration),
            "0x" + initializationInput.ParameterSeed.ToString("x16", CultureInfo.InvariantCulture),
            ConsumedVersions.InitializationRecord(),
            parameterTensorPack,
            parameterGenerationId,
            initialStateTensorPackOrNull
        );
    }

    internal static string RequireSeed(string? value)
    {
        if (
            value is null
            || value.Length != 18
            || !value.StartsWith("0x", StringComparison.Ordinal)
            || !HexDigestFormat.IsLowerHex(value.AsSpan(2))
        )
        {
            throw new InitializationRecordException(
                "parameter_seed must be 0x plus exactly sixteen lowercase hexadecimal digits."
            );
        }

        return value;
    }

    internal void RequireLineage(ModelConfiguration modelConfiguration, string initializationIdentitySha256)
    {
        if (
            InitialStateTensorPackOrNull is null
            || !string.Equals(
                ModelSha256,
                ModelConfigurationIdentity.ComputeSha256(modelConfiguration),
                StringComparison.Ordinal
            )
            || !string.Equals(
                InitializationRecordCodec.ComputeSha256(InitializationRecordCodec.Encode(this)),
                initializationIdentitySha256,
                StringComparison.Ordinal
            )
        )
        {
            throw new InitializationRecordException(
                "Initialization record does not bind the admitted model and generation ledger root."
            );
        }
    }

    internal static ArtifactReference SnapshotTensorPack(ArtifactReference? value, string expectedName)
    {
        ArgumentNullException.ThrowIfNull(value);
        ArtifactReference snapshot = new(
            value.Name,
            value.ContractId,
            value.MediaType,
            value.Path,
            value.ByteCount,
            value.Sha256
        );
        if (
            !string.Equals(snapshot.Name, expectedName, StringComparison.Ordinal)
            || !string.Equals(snapshot.ContractId, "kamerton:tensorpack:1.0", StringComparison.Ordinal)
            || !string.Equals(snapshot.MediaType, "application/vnd.kamerton.tensorpack.v1", StringComparison.Ordinal)
        )
        {
            throw new InitializationRecordException($"{expectedName} must use its exact TensorPack artifact identity.");
        }

        InitializationRecordValidation.RequirePath(snapshot.Path);
        InitializationRecordValidation.RequireByteCount(snapshot.ByteCount);
        _ = InitializationJson.RequireSha256(snapshot.Sha256);
        return snapshot;
    }
}

/// <summary>Raised when ordinary initialization lineage is malformed or inconsistent.</summary>
public sealed class InitializationRecordException(string message, Exception? innerException = null)
    : ArgumentException(message, innerException);
