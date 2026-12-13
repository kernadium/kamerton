using System;
using System.IO;
using System.Threading;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner.Training;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Executions;

/// <summary>Owns private, reopenable bytes for one complete native training checkpoint.</summary>
/// <remarks>
/// Dispose every returned read stream before disposing this handle. Loading borrows, never consumes, the handle.
/// </remarks>
public sealed class EducationalExecutionCheckpoint : IDisposable
{
    private readonly Lock storageLock = new();
    private readonly ITensorPackStagedDestination parameterStage;
    private readonly IDisposable parameterStorage;
    private readonly EducationalTrainingStateDumpResult dumped;
    private bool disposed;

    internal EducationalExecutionCheckpoint(
        string configurationSha256,
        ulong updateCount,
        ITensorPackStagedDestination parameterStage,
        IDisposable parameterStorage,
        EducationalTrainingStateDumpResult dumped
    )
    {
        this.parameterStage = parameterStage;
        this.parameterStorage = parameterStorage;
        this.dumped = dumped;
        ConfigurationSha256 = configurationSha256;
        UpdateCount = updateCount;
        ParameterGenerationId = dumped.Artifact.ParameterArtifact.ParameterGenerationId;
        ParameterByteCount = dumped.Artifact.ParameterArtifact.ByteCount;
        ParameterSha256 = dumped.Artifact.ParameterArtifact.Sha256;
        CompositeSha256 = dumped.Artifact.CompositeSha256;
        LastResetEventSha256 = dumped.Artifact.LastResetEventSha256;
    }

    /// <summary>Gets the existing complete configuration identity; metadata remains readable after disposal.</summary>
    public string ConfigurationSha256 { get; }

    /// <summary>Gets the source initialization record authenticated by the saved generation ledger root.</summary>
    public InitializationRecord InitializationRecord => dumped.Artifact.InitializationRecord;

    /// <summary>Gets the exact saved FP32 primary generation identity.</summary>
    public ParameterGenerationId ParameterGenerationId { get; }

    /// <summary>Gets the saved uint64 optimizer update count without conversion or reconstruction.</summary>
    public ulong UpdateCount { get; }

    /// <summary>Gets the existing authenticated binding of parameter, optimizer descriptor and reset event.</summary>
    public string CompositeSha256 { get; }

    /// <summary>Gets the exact parameter TensorPack byte extent.</summary>
    public ulong ParameterByteCount { get; }

    /// <summary>Gets the parameter TensorPack SHA-256.</summary>
    public string ParameterSha256 { get; }

    /// <summary>Gets the last reset event identity, or null when no reset has occurred.</summary>
    public string? LastResetEventSha256 { get; }

    /// <summary>Gets private immutable reset-event bytes, or an empty span when no reset has occurred.</summary>
    public ReadOnlySpan<byte> LastResetEventPayload
    {
        get
        {
            lock (storageLock)
            {
                ObjectDisposedException.ThrowIf(disposed, this);
                return dumped.Artifact.LastResetEventPayload;
            }
        }
    }

    /// <summary>
    /// Opens a fresh read-only parameter stream. The caller closes it before disposing the checkpoint.
    /// </summary>
    public Stream OpenParameters()
    {
        lock (storageLock)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return parameterStage.OpenStagedSource();
        }
    }

    /// <summary>Opens a fresh read-only optimizer TensorPack stream, owned by the caller.</summary>
    public Stream OpenOptimizerState()
    {
        return OpenOptimizerMember(OptimizerArtifactMember.StateTensorPack);
    }

    /// <summary>Opens the existing read-only canonical optimizer descriptor, owned by the caller.</summary>
    public Stream OpenOptimizerDescriptor()
    {
        return OpenOptimizerMember(OptimizerArtifactMember.Descriptor);
    }

    /// <summary>Opens the existing read-only generation ledger, owned by the caller.</summary>
    public Stream OpenGenerationLedger()
    {
        return OpenOptimizerMember(OptimizerArtifactMember.NeuronResetGenerationLedger);
    }

    /// <summary>Releases private storage; identity metadata survives, but new reads and loads refuse.</summary>
    public void Dispose()
    {
        lock (storageLock)
        {
            if (disposed)
            {
                return;
            }

            disposed = true;
            try
            {
                dumped.Dispose();
            }
            finally
            {
                parameterStorage.Dispose();
            }
        }
    }

    internal EducationalTrainingSnapshot ReadState(EducationalTrainingState destination)
    {
        lock (storageLock)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            // The existing optimizer loader consumes its source container; lend nonowning ports, not the handle's
            // leases.
            using OptimizerStateArtifactSources borrowed = dumped.OptimizerSources.Borrow();
            using Stream parameters = parameterStage.OpenStagedSource();
            return destination.ReadEngineState(parameters, borrowed, dumped.Artifact);
        }
    }

    private Stream OpenOptimizerMember(OptimizerArtifactMember member)
    {
        lock (storageLock)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return dumped.OptimizerSources.GetSource(member).OpenSource();
        }
    }
}
