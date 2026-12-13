using System;
using System.IO;
using System.Numerics;
using System.Threading;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Runner.Training;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner.Executions;

/// <summary>A reusable owner of the existing parameter, optimizer and reset-lineage checkpoint members.</summary>
/// <remarks>
/// Read streams belong to the caller and must close before this handle is disposed. No combined wire format is
/// introduced.
/// </remarks>
public sealed class OptimizedExecutionCheckpoint : IDisposable
{
    private readonly Lock storageLock = new();
    private readonly RunnerTensorPackStage parameters;
    private readonly EngineStateArtifact parameterArtifact;
    private readonly OptimizerStateArtifactSources optimizer;
    private readonly PayloadIdentity descriptor;
    private readonly NeuronResetEvent? lastResetEvent;
    private readonly byte[] resetEventPayload;
    private bool disposed;

    internal OptimizedExecutionCheckpoint(
        string configurationSha256,
        ulong updateCount,
        RunnerTensorPackStage parameters,
        EngineStateArtifact parameterArtifact,
        OptimizerStateArtifactSources optimizer,
        InitializationRecord initializationRecord,
        NeuronResetEvent? lastResetEvent
    )
    {
        this.parameters = parameters;
        this.parameterArtifact = parameterArtifact;
        this.optimizer = optimizer;
        InitializationRecord = initializationRecord;
        this.lastResetEvent = lastResetEvent;
        descriptor = PayloadIdentity.Create(optimizer.DescriptorBytes);
        resetEventPayload = lastResetEvent is null ? [] : NeuronResetEventCodec.Encode(lastResetEvent);
        LastResetEventSha256 = lastResetEvent is null ? null : NeuronResetEventCodec.Hash(resetEventPayload);
        ConfigurationSha256 = configurationSha256;
        UpdateCount = updateCount;
    }

    /// <summary>Gets the full immutable configuration identity, readable even after disposal.</summary>
    public string ConfigurationSha256 { get; }

    /// <summary>Gets the source initialization record authenticated by the saved generation ledger root.</summary>
    public InitializationRecord InitializationRecord { get; }

    /// <summary>Gets the saved primary generation, without restoring a graph.</summary>
    public ParameterGenerationId ParameterGenerationId => parameterArtifact.ParameterGenerationId;

    /// <summary>Gets the exact uint64 diagnostic optimizer update count.</summary>
    public ulong UpdateCount { get; }

    /// <summary>Gets the parameter TensorPack byte extent.</summary>
    public ulong ParameterByteCount => parameterArtifact.ByteCount;

    /// <summary>Gets the parameter TensorPack SHA-256.</summary>
    public string ParameterSha256 => parameterArtifact.Sha256;

    /// <summary>
    /// Gets the existing optimizer descriptor identity binding configuration, generation, optimizer state and ledger.
    /// </summary>
    public string OptimizerDescriptorSha256 => descriptor.Sha256;

    /// <summary>Gets the saved reset-event SHA-256, or null when no reset has occurred.</summary>
    public string? LastResetEventSha256 { get; }

    /// <summary>Gets private immutable canonical reset-event bytes, empty when no reset has occurred.</summary>
    public ReadOnlySpan<byte> LastResetEventPayload
    {
        get
        {
            lock (storageLock)
            {
                ObjectDisposedException.ThrowIf(disposed, this);
                return resetEventPayload;
            }
        }
    }

    /// <summary>
    /// Opens a fresh read-only parameter stream; the caller closes it before disposing the checkpoint.
    /// </summary>
    public Stream OpenParameters()
    {
        lock (storageLock)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return parameters.OpenStagedSource();
        }
    }

    /// <summary>Opens a fresh read-only optimizer TensorPack stream owned by the caller.</summary>
    public Stream OpenOptimizerState()
    {
        return OpenMember(OptimizerArtifactMember.StateTensorPack);
    }

    /// <summary>Opens the existing canonical read-only optimizer descriptor owned by the caller.</summary>
    public Stream OpenOptimizerDescriptor()
    {
        return OpenMember(OptimizerArtifactMember.Descriptor);
    }

    /// <summary>Opens a fresh read-only generation ledger stream owned by the caller.</summary>
    public Stream OpenGenerationLedger()
    {
        return OpenMember(OptimizerArtifactMember.NeuronResetGenerationLedger);
    }

    /// <summary>Releases private storage. Identity metadata remains readable, but new reads and loads refuse.</summary>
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
                optimizer.Dispose();
            }
            finally
            {
                parameters.Dispose();
            }
        }
    }

    internal OptimizedTrainingSnapshot<TStorage> ReadState<TStorage>(OptimizedTrainingState<TStorage> destination)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // Lock order: native execution, training owner, checkpoint. No caller callbacks run under these locks.
        lock (storageLock)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            using OptimizerStateArtifactSources borrowed = optimizer.Borrow();
            using Stream source = parameters.OpenStagedSource();
            return destination.ReadCheckpoint(
                source,
                parameterArtifact,
                borrowed,
                descriptor,
                InitializationRecord,
                lastResetEvent
            );
        }
    }

    private Stream OpenMember(OptimizerArtifactMember member)
    {
        lock (storageLock)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return optimizer.GetSource(member).OpenSource();
        }
    }
}
