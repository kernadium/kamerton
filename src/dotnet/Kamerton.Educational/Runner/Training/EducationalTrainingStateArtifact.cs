using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.Educational.Runner.Training;

/// <summary>One authenticated binding over every member of a complete training checkpoint.</summary>
internal sealed class EducationalTrainingStateArtifact
{
    private const string Domain = "kamerton:educational_training_state:1.0";
    private readonly byte[] lastResetEventPayload;

    internal EducationalTrainingStateArtifact(
        EngineStateArtifact parameterArtifact,
        PayloadIdentity optimizerDescriptor,
        InitializationRecord initializationRecord,
        NeuronResetEvent? lastResetEvent,
        ReadOnlySpan<byte> lastResetEventPayload,
        string? lastResetEventSha256,
        string compositeSha256
    )
    {
        ParameterArtifact = parameterArtifact ?? throw new ArgumentNullException(nameof(parameterArtifact));
        OptimizerDescriptor = optimizerDescriptor ?? throw new ArgumentNullException(nameof(optimizerDescriptor));
        InitializationRecord = initializationRecord ?? throw new ArgumentNullException(nameof(initializationRecord));
        LastResetEvent = lastResetEvent;
        this.lastResetEventPayload = lastResetEventPayload.ToArray();
        LastResetEventSha256 = lastResetEventSha256;
        CompositeSha256 = compositeSha256 ?? throw new ArgumentNullException(nameof(compositeSha256));
    }

    internal string CompositeSha256 { get; }

    internal InitializationRecord InitializationRecord { get; }

    internal NeuronResetEvent? LastResetEvent { get; }

    internal ReadOnlySpan<byte> LastResetEventPayload => lastResetEventPayload;

    internal string? LastResetEventSha256 { get; }

    internal PayloadIdentity OptimizerDescriptor { get; }

    internal EngineStateArtifact ParameterArtifact { get; }

    internal static EducationalTrainingStateArtifact Create(
        EngineStateArtifact parameterArtifact,
        PayloadIdentity optimizerDescriptor,
        InitializationRecord initializationRecord,
        NeuronResetEvent? lastResetEvent,
        ReadOnlySpan<byte> lastResetEventPayload,
        string? lastResetEventSha256
    )
    {
        string compositeSha256 = ComputeSha256(
            parameterArtifact,
            optimizerDescriptor,
            lastResetEvent,
            lastResetEventPayload,
            lastResetEventSha256
        );
        return new EducationalTrainingStateArtifact(
            parameterArtifact,
            optimizerDescriptor,
            initializationRecord,
            lastResetEvent,
            lastResetEventPayload,
            lastResetEventSha256,
            compositeSha256
        );
    }

    internal void RequireAuthenticated()
    {
        RequireEventEvidence();
        string observed = ComputeSha256(
            ParameterArtifact,
            OptimizerDescriptor,
            LastResetEvent,
            lastResetEventPayload,
            LastResetEventSha256
        );
        if (
            !HexDigestFormat.IsLowerSha256(CompositeSha256)
            || !CryptographicOperations.FixedTimeEquals(
                Convert.FromHexString(CompositeSha256),
                Convert.FromHexString(observed)
            )
        )
        {
            throw new EngineStateException("Whole-state checkpoint members do not match the composite SHA-256.");
        }
    }

    private static string ComputeSha256(
        EngineStateArtifact parameterArtifact,
        PayloadIdentity optimizerDescriptor,
        NeuronResetEvent? lastResetEvent,
        ReadOnlySpan<byte> lastResetEventPayload,
        string? lastResetEventSha256
    )
    {
        ArgumentNullException.ThrowIfNull(parameterArtifact);
        ArgumentNullException.ThrowIfNull(optimizerDescriptor);
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendString(hash, Domain);
        AppendUInt64(hash, parameterArtifact.ByteCount);
        AppendString(hash, parameterArtifact.Sha256);
        AppendString(hash, parameterArtifact.ParameterGenerationId.Value);
        AppendUInt64(hash, optimizerDescriptor.ByteCount);
        AppendString(hash, optimizerDescriptor.Sha256);
        Span<byte> presence = [lastResetEvent is null ? (byte)0 : (byte)1];
        hash.AppendData(presence);
        AppendString(hash, lastResetEventSha256 ?? string.Empty);
        AppendPayload(hash, lastResetEventPayload);
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    private void RequireEventEvidence()
    {
        if (LastResetEvent is null)
        {
            if (lastResetEventPayload.Length != 0 || LastResetEventSha256 is not null)
            {
                throw new EngineStateException("Whole-state checkpoint has orphaned reset-event evidence.");
            }

            return;
        }

        byte[] canonicalPayload = NeuronResetEventCodec.Encode(LastResetEvent);
        if (
            !HexDigestFormat.IsLowerSha256(LastResetEventSha256)
            || !canonicalPayload.AsSpan().SequenceEqual(lastResetEventPayload)
            || !string.Equals(
                NeuronResetEventCodec.Hash(canonicalPayload),
                LastResetEventSha256,
                StringComparison.Ordinal
            )
        )
        {
            throw new EngineStateException("Whole-state checkpoint reset-event value, bytes, and SHA-256 disagree.");
        }
    }

    private static void AppendPayload(IncrementalHash hash, ReadOnlySpan<byte> payload)
    {
        AppendUInt64(hash, checked((ulong)payload.Length));
        hash.AppendData(payload);
    }

    private static void AppendString(IncrementalHash hash, string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        AppendPayload(hash, bytes);
    }

    private static void AppendUInt64(IncrementalHash hash, ulong value)
    {
        Span<byte> encoded = stackalloc byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(encoded, value);
        hash.AppendData(encoded);
    }
}

/// <summary>Completed outer artifact plus the bounded optimizer member leases it authenticates.</summary>
internal sealed class EducationalTrainingStateDumpResult : IDisposable
{
    internal EducationalTrainingStateDumpResult(
        EducationalTrainingStateArtifact artifact,
        OptimizerStateArtifactSources optimizerSources
    )
    {
        Artifact = artifact ?? throw new ArgumentNullException(nameof(artifact));
        OptimizerSources = optimizerSources ?? throw new ArgumentNullException(nameof(optimizerSources));
    }

    internal EducationalTrainingStateArtifact Artifact { get; }

    internal OptimizerStateArtifactSources OptimizerSources { get; }

    public void Dispose()
    {
        OptimizerSources.Dispose();
    }
}
