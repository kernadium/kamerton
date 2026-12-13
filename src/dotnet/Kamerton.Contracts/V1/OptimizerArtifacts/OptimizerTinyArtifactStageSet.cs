using System;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Bounded in-memory stage adapter for whole-byte codec entry points.</summary>
internal sealed class OptimizerTinyArtifactStageSet : IOptimizerArtifactStageSet, IDisposable
{
    internal const ulong MaximumMemberByteCount = 16UL * 1024UL * 1024UL;

    private readonly OptimizerTinyMemoryStageMember?[] members = new OptimizerTinyMemoryStageMember?[
        OptimizerArtifactMemberContract.MemberCount
    ];
    private bool aborted;
    private bool completed;

    public IOptimizerBoundedByteSink BeginExact(OptimizerArtifactMember member, ulong byteCount)
    {
        OptimizerArtifactMemberContract.RequireOpen(aborted, completed);
        int memberIndex = OptimizerArtifactMemberContract.GetIndex(member);
        ulong maximumByteCount =
            member == OptimizerArtifactMember.Descriptor
                ? OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount
                : MaximumMemberByteCount;
        if (byteCount is 0 || byteCount > maximumByteCount)
        {
            throw new OptimizerException("Whole-byte optimizer codec adapter is limited to small artifacts.");
        }

        if (members[memberIndex] is not null)
        {
            throw new InvalidOperationException("Optimizer artifact member was already staged.");
        }

        OptimizerTinyMemoryStageMember staged = new(byteCount);
        members[memberIndex] = staged;
        return staged;
    }

    public IOptimizerOwnedBoundedByteSource Reopen(OptimizerArtifactMember member)
    {
        OptimizerArtifactMemberContract.RequireOpen(aborted, completed);
        OptimizerTinyMemoryStageMember staged = OptimizerArtifactMemberContract.RequireStagedMember(members, member);
        return staged.IsSealed
            ? staged.CaptureSource()
            : throw new InvalidOperationException("Optimizer artifact member must be sealed before reopening.");
    }

    public PayloadIdentity Seal(OptimizerArtifactMember member)
    {
        OptimizerArtifactMemberContract.RequireOpen(aborted, completed);
        return OptimizerArtifactMemberContract.RequireStagedMember(members, member).Seal();
    }

    public void Complete()
    {
        OptimizerArtifactMemberContract.RequireOpen(aborted, completed);
        foreach (OptimizerTinyMemoryStageMember? member in members)
        {
            if (member is null || !member.IsSealed)
            {
                throw new InvalidOperationException("Optimizer artifact stage set is incomplete.");
            }
        }

        foreach (OptimizerTinyMemoryStageMember? member in members)
        {
            member?.Dispose();
        }

        completed = true;
    }

    public void Abort()
    {
        if (aborted)
        {
            return;
        }

        if (completed)
        {
            throw new InvalidOperationException("Completed optimizer artifact stage set cannot be aborted.");
        }

        foreach (OptimizerTinyMemoryStageMember? member in members)
        {
            member?.Dispose();
        }

        aborted = true;
        completed = false;
    }

    public void Dispose()
    {
        if (!completed)
        {
            Abort();
        }
    }
}
