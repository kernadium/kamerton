using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>Checks the closed boundary between shared state records and engine-owned state.</summary>
internal static class OptimizerOwnedState
{
    internal static OptimizerException NotClaimed() => new("The engine policy does not claim this parameter state.");

    internal static OptimizerParameterMomentState Decode<TDescriptor, TPolicy, TRecord>(
        OptimizerVariant variant,
        TDescriptor descriptor,
        int parameterIndex,
        IReadOnlyDictionary<string, TRecord> records
    )
        where TDescriptor : IParameterShape
        where TPolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
    {
        OptimizerStateRecordDescriptor[] entries = RequireEntries(
            descriptor,
            parameterIndex,
            TPolicy.CreateOwnedParameterEntries(variant, descriptor, parameterIndex)
        );
        return RequireState(
            descriptor,
            TPolicy.DecodeOwnedParameterState(variant, descriptor, OptimizerOwnedRecordLookup.Create(entries, records))
        );
    }

    internal static OptimizerStateRecordDescriptor[] RequireEntries(
        IParameterShape parameter,
        int parameterIndex,
        OptimizerStateRecordDescriptor[] entries
    )
    {
        if (entries is null || entries.Length == 0)
        {
            throw new OptimizerException("Owned parameter records must be nonempty.");
        }
        HashSet<string> names = [with(StringComparer.Ordinal)];
        foreach (OptimizerStateRecordDescriptor record in entries)
        {
            if (
                record is null
                || record.ParameterIndex != parameterIndex
                || !record.Name.StartsWith(parameter.Name.CanonicalName + ".", StringComparison.Ordinal)
                || !Enum.IsDefined(record.Role)
                || record.Role <= OptimizerStateRecordRole.UpdateCount
                || !names.Add(record.Name)
            )
            {
                throw new OptimizerException("Owned parameter record name, index or role is invalid.");
            }
        }
        return (OptimizerStateRecordDescriptor[])entries.Clone();
    }

    internal static OptimizerParameterMomentState RequireState(
        IParameterShape parameter,
        OptimizerParameterMomentState state
    )
    {
        if (
            state is null
            || state.HasSecondMoment
            || state.FirstMoment.StorageKind != OptimizerMomentStorageKind.EngineOwned
            || !state.FirstMoment.Shape.Equals(parameter.Shape)
            || !string.Equals(state.Name.CanonicalName, parameter.Name.CanonicalName, StringComparison.Ordinal)
        )
        {
            throw new OptimizerException("Owned state name, shape or representation is invalid.");
        }
        return state;
    }
}
