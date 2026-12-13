using System;
using System.IO;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.RunnerSupport;

/// <summary>Runner-owned private filesystem implementation of the closed optimizer stage port.</summary>
internal sealed class RunnerOptimizerArtifactStageSet : IOptimizerArtifactStageSet, IDisposable
{
    private readonly RunnerOptimizerArtifactMember?[] members = new RunnerOptimizerArtifactMember?[
        OptimizerArtifactMemberContract.MemberCount
    ];
    private readonly RunnerOptimizerArtifactStorage storage = new();
    private bool aborted;
    private bool completed;

    internal string StagingDirectory => storage.DirectoryPath;

    public IOptimizerBoundedByteSink BeginExact(OptimizerArtifactMember member, ulong byteCount)
    {
        OptimizerArtifactMemberContract.RequireOpen(aborted, completed);
        int memberIndex = OptimizerArtifactMemberContract.GetIndex(member);
        ulong maximumByteCount =
            member == OptimizerArtifactMember.Descriptor
                ? OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount
                : long.MaxValue;
        if (byteCount is 0 || byteCount > maximumByteCount)
        {
            throw new OptimizerException("Optimizer artifact member has an invalid filesystem extent.");
        }

        if (members[memberIndex] is not null)
        {
            throw new InvalidOperationException("Optimizer artifact member was already staged.");
        }

        string memberPath = Path.Combine(storage.DirectoryPath, OptimizerArtifactMemberContract.GetName(member));
        RunnerOptimizerArtifactMember staged = new(memberPath, byteCount);
        storage.Register(staged);
        members[memberIndex] = staged;
        return staged;
    }

    public IOptimizerOwnedBoundedByteSource Reopen(OptimizerArtifactMember member)
    {
        OptimizerArtifactMemberContract.RequireOpen(aborted, completed);
        RunnerOptimizerArtifactMember staged = OptimizerArtifactMemberContract.RequireStagedMember(members, member);
        _ = staged.IsSealed
            ? true
            : throw new InvalidOperationException("Optimizer artifact member must be sealed before reopening.");

        return new RunnerOptimizerArtifactSource(storage, staged.StagedPath, staged.ByteCount);
    }

    public PayloadIdentity Seal(OptimizerArtifactMember member)
    {
        OptimizerArtifactMemberContract.RequireOpen(aborted, completed);
        return OptimizerArtifactMemberContract.RequireStagedMember(members, member).Seal();
    }

    public void Complete()
    {
        OptimizerArtifactMemberContract.RequireOpen(aborted, completed);
        foreach (RunnerOptimizerArtifactMember? member in members)
        {
            if (member is null || !member.IsSealed)
            {
                throw new InvalidOperationException("Optimizer artifact stage set is incomplete.");
            }
        }

        completed = true;
        storage.CompleteOwner();
    }

    public void Abort()
    {
        if (completed)
        {
            throw new InvalidOperationException("Completed optimizer artifact stage set cannot be aborted.");
        }

        aborted = true;
        completed = false;
        storage.Abort();
    }

    public void Dispose()
    {
        if (!completed)
        {
            Abort();
        }
    }
}
