using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Derives semantic and physical optimizer-state record inventories.</summary>
internal static class OptimizerStateRecordLayout<TPlan, TDescriptor, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPolicy : struct, IOptimizerStateLayoutPolicy<TPlan, TDescriptor>
{
    internal static OptimizerStateRecordDescriptor[] CreateSemantic(
        TPlan parameterPlan,
        OptimizerVariant optimizerVariant
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        _ = OptimizerVariantContract.GetId(optimizerVariant);
        List<OptimizerStateRecordDescriptor> entries = [];
        HashSet<string> names = [with(StringComparer.Ordinal)];
        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            OptimizerStateRecordDescriptor[] parameterEntries = CreateParameterEntries(
                parameterPlan[parameterIndex],
                optimizerVariant,
                parameterIndex
            );
            foreach (OptimizerStateRecordDescriptor entry in parameterEntries)
            {
                if (!names.Add(entry.Name))
                {
                    throw new OptimizerException("Optimizer-state record inventory repeats a name.");
                }
                entries.Add(entry);
            }
        }

        OptimizerStateRecordDescriptor[] ageEntries = OptimizerStateRecordInventory.CreateAgeEntries(
            TPolicy.CountCohorts(parameterPlan)
        );
        entries.AddRange(ageEntries);
        return [.. entries];
    }

    internal static OptimizerStateRecordDescriptor[] CreatePhysical(
        TPlan parameterPlan,
        OptimizerVariant optimizerVariant
    )
    {
        OptimizerStateRecordDescriptor[] entries = CreateSemantic(parameterPlan, optimizerVariant);
        Array.Sort(entries, OptimizerStateRecordInventory.ComparePhysicalNames);
        return entries;
    }

    internal static OptimizerStateRecordDescriptor[] CreateParameterEntries(
        TDescriptor descriptor,
        OptimizerVariant optimizerVariant,
        int parameterIndex
    )
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        if (TPolicy.GetMomentStorageKind(optimizerVariant, descriptor) == OptimizerMomentStorageKind.EngineOwned)
        {
            return OptimizerOwnedState.RequireEntries(
                descriptor,
                parameterIndex,
                TPolicy.CreateOwnedParameterEntries(optimizerVariant, descriptor, parameterIndex)
            );
        }
        return OptimizerStateRecordInventory.CreateParameterEntries(
            descriptor,
            TPolicy.GetMomentStorageKind(optimizerVariant, descriptor),
            parameterIndex
        );
    }
}
