using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>Owned in-memory byte sources for resuming one retained optimizer selftest state.</summary>
internal sealed class OwnedOptimizerSelftestSources : IDisposable
{
    private readonly OptimizerMemoryBoundedByteSource parameters;
    private readonly OptimizerMemoryBoundedByteSource descriptor;
    private readonly OptimizerMemoryBoundedByteSource state;
    private readonly OptimizerMemoryBoundedByteSource ledger;

    internal OwnedOptimizerSelftestSources(RetainedOptimizerSelftestState retained)
    {
        ArgumentNullException.ThrowIfNull(retained);
        OptimizerMemoryBoundedByteSource? ownedParameters = null;
        OptimizerMemoryBoundedByteSource? ownedDescriptor = null;
        OptimizerMemoryBoundedByteSource? ownedState = null;
        OptimizerMemoryBoundedByteSource? ownedLedger = null;
        try
        {
            ownedParameters = OptimizerMemoryBoundedByteSource.TakeOwnership(retained.Parameters.CopyBytes());
            ownedDescriptor = OptimizerMemoryBoundedByteSource.TakeOwnership(retained.Descriptor.CopyBytes());
            ownedState = OptimizerMemoryBoundedByteSource.TakeOwnership(retained.State.CopyBytes());
            ownedLedger = OptimizerMemoryBoundedByteSource.TakeOwnership(retained.Ledger.CopyBytes());
            ParameterSha256 = retained.Parameters.Identity.Sha256;
            DescriptorSha256 = retained.Descriptor.Identity.Sha256;
            InitializationBytes = retained.Initialization.CopyBytes();
            ResetBytes = retained.Reset?.CopyBytes() ?? [];
            ResetSha256 = retained.Reset?.Identity.Sha256;
            parameters = ownedParameters;
            descriptor = ownedDescriptor;
            state = ownedState;
            ledger = ownedLedger;
        }
        catch
        {
            ownedLedger?.Dispose();
            ownedState?.Dispose();
            ownedDescriptor?.Dispose();
            ownedParameters?.Dispose();
            throw;
        }
    }

    internal IOptimizerBoundedByteSource Parameters => parameters;

    internal string ParameterSha256 { get; }

    internal IOptimizerBoundedByteSource Descriptor => descriptor;

    internal string DescriptorSha256 { get; }

    internal IOptimizerBoundedByteSource State => state;

    internal IOptimizerBoundedByteSource Ledger => ledger;

    internal byte[] InitializationBytes { get; }

    internal byte[] ResetBytes { get; }

    internal string? ResetSha256 { get; }

    public void Dispose()
    {
        ledger.Dispose();
        state.Dispose();
        descriptor.Dispose();
        parameters.Dispose();
    }
}
