using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport;

/// <summary>Borrowed graph metadata; the engine retains its role and configuration rules.</summary>
internal interface IOptimizerParameterShape : IParameterShape { }

/// <summary>
/// Engine-owned graph-role rule, statically bound without a copied or boxed plan. A parameter
/// whose storage kind is EngineOwned is one whose saved state the engine claims: the shared
/// layout, record values, decoding and admission then reach that state only through the four
/// owned-state members below, which name no optimizer. Their defaults refuse, so a policy that
/// never returns EngineOwned keeps today's shared AdamW handling for every parameter.
/// </summary>
internal interface IOptimizerMomentStoragePolicy<TDescriptor>
    where TDescriptor : IParameterShape
{
    static abstract OptimizerMomentStorageKind GetMomentStorageKind(OptimizerVariant variant, TDescriptor descriptor);

    /// <summary>
    /// The records a claimed parameter saves, in their semantic order. The shared layout checks
    /// that the list is nonempty, carries this parameter index and name prefix, uses no shared
    /// record role and repeats no record name.
    /// </summary>
    static virtual OptimizerStateRecordDescriptor[] CreateOwnedParameterEntries(
        OptimizerVariant variant,
        TDescriptor descriptor,
        int parameterIndex
    )
    {
        throw OptimizerOwnedState.NotClaimed();
    }

    /// <summary>
    /// The values one owned record serializes, taken from the claimed parameter's state. The
    /// shared encoder checks their element type and count against the record.
    /// </summary>
    static virtual OptimizerStateRecordValues SelectOwnedRecordValues(
        OptimizerStateRecordDescriptor record,
        OptimizerParameterMomentState state
    )
    {
        throw OptimizerOwnedState.NotClaimed();
    }

    /// <summary>
    /// Builds a claimed parameter's state from its authenticated records, which the lookup exposes
    /// by name and only for this parameter. The shared decoder checks the returned name and shape.
    /// </summary>
    static virtual OptimizerParameterMomentState DecodeOwnedParameterState(
        OptimizerVariant variant,
        TDescriptor descriptor,
        OptimizerOwnedRecordLookup records
    )
    {
        throw OptimizerOwnedState.NotClaimed();
    }

    /// <summary>Refuses a claimed parameter's state that the engine's own representation rules reject.</summary>
    static virtual void RequireOwnedParameterState(
        OptimizerVariant variant,
        TDescriptor descriptor,
        OptimizerParameterMomentState state
    )
    {
        throw OptimizerOwnedState.NotClaimed();
    }

    /// <summary>
    /// A deep copy of a claimed parameter's state that shares no array with the source, for
    /// immutable record emission.
    /// </summary>
    static virtual OptimizerParameterMomentState CaptureOwnedParameterState(
        TDescriptor descriptor,
        OptimizerParameterMomentState state
    )
    {
        throw OptimizerOwnedState.NotClaimed();
    }
}

/// <summary>OPT-STATE-001 tensor-local block dimensions, independent of an engine's graph roles.</summary>
internal static class OptimizerMomentShape
{
    internal const ulong BlockSize = 256;

    internal static ulong GetScaleCount(TensorShape shape)
    {
        ulong elementCount = shape.ElementCount;
        return checked((elementCount / BlockSize) + (elementCount % BlockSize == 0 ? 0UL : 1UL));
    }
}
