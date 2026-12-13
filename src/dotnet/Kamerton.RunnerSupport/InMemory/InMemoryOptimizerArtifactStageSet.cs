using System;
using System.IO;
using System.Threading;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.RunnerSupport.InMemory;

/// <summary>Private optimizer member stages sharing one caller-owned memory store and aggregate budget.</summary>
internal sealed class InMemoryOptimizerArtifactStageSet : IOptimizerArtifactStageSet, IDisposable
{
    private readonly InMemoryStagedArtifactStore store;
    private readonly Lock sync = new();
    private readonly MemoryMember?[] members = new MemoryMember?[OptimizerArtifactMemberContract.MemberCount];
    private int leaseCount = 1;
    private bool completed;
    private bool aborted;

    internal InMemoryOptimizerArtifactStageSet(InMemoryStagedArtifactStore store)
    {
        this.store = store;
    }

    public IOptimizerBoundedByteSink BeginExact(OptimizerArtifactMember member, ulong byteCount)
    {
        lock (sync)
        {
            EnsureOpen();
            int index = GetIndex(member);
            ulong maximum =
                member == OptimizerArtifactMember.Descriptor
                    ? OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount
                    : long.MaxValue;
            if (byteCount is 0 || byteCount > maximum)
            {
                throw new OptimizerException("Optimizer artifact member has an invalid in-memory extent.");
            }

            if (members[index] is not null)
            {
                throw new InvalidOperationException("Optimizer artifact member was already staged.");
            }

            InMemoryArtifactStage stage = store.CreateStage(OptimizerArtifactMemberContract.GetName(member), byteCount);
            try
            {
                members[index] = new MemoryMember(stage, byteCount);
                return members[index]!;
            }
            catch
            {
                stage.Dispose();
                throw;
            }
        }
    }

    public IOptimizerOwnedBoundedByteSource Reopen(OptimizerArtifactMember member)
    {
        lock (sync)
        {
            EnsureOpen();
            MemoryMember captured = RequireMember(member);
            if (!captured.IsSealed)
            {
                throw new InvalidOperationException("Optimizer artifact member must be sealed before reopening.");
            }

            MemorySource source = new(this, captured);
            leaseCount = checked(leaseCount + 1);
            return source;
        }
    }

    public PayloadIdentity Seal(OptimizerArtifactMember member)
    {
        lock (sync)
        {
            EnsureOpen();
            return RequireMember(member).Seal();
        }
    }

    public void Complete()
    {
        lock (sync)
        {
            EnsureOpen();
            foreach (MemoryMember? member in members)
            {
                if (member is null || !member.IsSealed)
                {
                    throw new InvalidOperationException("Optimizer artifact stage set is incomplete.");
                }
            }

            completed = true;
            Release();
        }
    }

    public void Abort()
    {
        lock (sync)
        {
            if (completed)
            {
                throw new InvalidOperationException("Completed optimizer artifact stage set cannot be aborted.");
            }

            aborted = true;
            leaseCount = 0;
            Cleanup();
        }
    }

    public void Dispose()
    {
        lock (sync)
        {
            if (!completed)
            {
                Abort();
            }
        }
    }

    private void EnsureOpen()
    {
        if (completed || aborted)
        {
            throw new InvalidOperationException("Optimizer artifact stage set is already terminal.");
        }
    }

    private MemoryMember RequireMember(OptimizerArtifactMember member)
    {
        return members[GetIndex(member)]
            ?? throw new InvalidOperationException("Optimizer artifact member is not staged.");
    }

    private static int GetIndex(OptimizerArtifactMember member)
    {
        return member switch
        {
            OptimizerArtifactMember.Descriptor => 0,
            OptimizerArtifactMember.StateTensorPack => 1,
            OptimizerArtifactMember.NeuronResetGenerationLedger => 2,
            _ => throw new ArgumentOutOfRangeException(nameof(member)),
        };
    }

    private void Release()
    {
        lock (sync)
        {
            if (!aborted && --leaseCount == 0)
            {
                aborted = true;
                Cleanup();
            }
        }
    }

    private void Cleanup()
    {
        foreach (MemoryMember? member in members)
        {
            member?.Stage.Dispose();
        }
    }

    private sealed class MemoryMember(InMemoryArtifactStage stage, ulong byteCount) : IOptimizerBoundedByteSink
    {
        internal InMemoryArtifactStage Stage { get; } = stage;
        internal bool IsSealed { get; private set; }
        public ulong ByteCount { get; } = byteCount;

        public Stream OpenDestination()
        {
            return Stage.OpenDestination();
        }

        internal PayloadIdentity Seal()
        {
            StagedArtifact artifact = Stage.Seal();
            PayloadIdentity identity = new(artifact.ByteCount, artifact.Sha256);
            IsSealed = true;
            return identity;
        }
    }

    private sealed class MemorySource(InMemoryOptimizerArtifactStageSet owner, MemoryMember member)
        : IOptimizerOwnedBoundedByteSource
    {
        private bool disposed;
        public ulong ByteCount => member.ByteCount;

        public Stream OpenSource()
        {
            lock (owner.sync)
            {
                ObjectDisposedException.ThrowIf(disposed, this);
                return owner.aborted
                    ? throw new InvalidOperationException("Optimizer artifact source storage is closed.")
                    : member.Stage.OpenSource();
            }
        }

        public void Dispose()
        {
            lock (owner.sync)
            {
                if (!disposed)
                {
                    disposed = true;
                    owner.Release();
                }
            }
        }
    }
}
