using System;
using System.IO;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>The exact nonpersisted members of one optimizer-state artifact result.</summary>
internal enum OptimizerArtifactMember
{
    Descriptor,
    StateTensorPack,
    NeuronResetGenerationLedger,
}

/// <summary>Provides one authenticated byte extent through independently fresh readers.</summary>
public interface IOptimizerBoundedByteSource
{
    /// <summary>Gets the complete positive byte extent supplied by each reader.</summary>
    ulong ByteCount { get; }

    /// <summary>Opens the complete extent at byte zero; each call returns a fresh reader.</summary>
    Stream OpenSource();
}

/// <summary>Owns one reopened stage lease; the caller must dispose it after closing its readers.</summary>
internal interface IOptimizerOwnedBoundedByteSource : IOptimizerBoundedByteSource, IDisposable { }

/// <summary>Provides one private destination with an exact caller-declared byte extent.</summary>
internal interface IOptimizerBoundedByteSink
{
    ulong ByteCount { get; }

    /// <summary>Opens the empty private destination exactly once.</summary>
    Stream OpenDestination();
}

/// <summary>
/// Optimizer-owned port for one closed descriptor, state TensorPack, and generation-ledger stage.
/// Implementations keep every member private until all three authenticate and Complete succeeds.
/// </summary>
internal interface IOptimizerArtifactStageSet
{
    IOptimizerBoundedByteSink BeginExact(OptimizerArtifactMember member, ulong byteCount);

    /// <summary>Reopens a completely written member as a caller-owned, disposable storage lease.</summary>
    IOptimizerOwnedBoundedByteSource Reopen(OptimizerArtifactMember member);

    /// <summary>Authenticates and seals one completely written member.</summary>
    PayloadIdentity Seal(OptimizerArtifactMember member);

    /// <summary>Freezes exactly the three sealed members for runner adoption.</summary>
    void Complete();

    /// <summary>Discards every member; safe after any failure before runner adoption.</summary>
    void Abort();
}

/// <summary>Canonical names, slots and open-stage checks for the closed optimizer artifact members.</summary>
internal static class OptimizerArtifactMemberContract
{
    internal const int MemberCount = 3;

    internal static string GetName(OptimizerArtifactMember member)
    {
        return member switch
        {
            OptimizerArtifactMember.Descriptor => "descriptor",
            OptimizerArtifactMember.StateTensorPack => "state_tensorpack",
            OptimizerArtifactMember.NeuronResetGenerationLedger => "neuron_reset_generation_ledger",
            _ => throw new ArgumentOutOfRangeException(
                nameof(member),
                "Optimizer artifact member is outside the closed set."
            ),
        };
    }

    internal static int GetIndex(OptimizerArtifactMember member)
    {
        return member switch
        {
            OptimizerArtifactMember.Descriptor => 0,
            OptimizerArtifactMember.StateTensorPack => 1,
            OptimizerArtifactMember.NeuronResetGenerationLedger => 2,
            _ => throw new ArgumentOutOfRangeException(
                nameof(member),
                "Optimizer artifact member is outside the closed set."
            ),
        };
    }

    internal static TMember RequireStagedMember<TMember>(TMember?[] members, OptimizerArtifactMember member)
        where TMember : class
    {
        return members[GetIndex(member)]
            ?? throw new InvalidOperationException("Optimizer artifact member has not been staged.");
    }

    internal static void RequireOpen(bool aborted, bool completed)
    {
        if (aborted || completed)
        {
            throw new InvalidOperationException("Optimizer artifact stage set is already terminal.");
        }
    }
}
