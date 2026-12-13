using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Shared allocation preflight and fresh-moment construction for OPT-STATE-001 factories.</summary>
internal static class OptimizerStateFactorySupport
{
    internal static OptimizerMomentStorageKind[] PreflightMomentAllocations<TDescriptor, TPolicy>(
        OptimizerVariant optimizerVariant,
        IReadOnlyList<TDescriptor> parameterPlan,
        ulong cohortCount
    )
        where TDescriptor : IParameterShape
        where TPolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        _ = OptimizerVariantContract.GetId(optimizerVariant);
        OptimizerMomentStorageKind[] storagePlan = new OptimizerMomentStorageKind[parameterPlan.Count];
        for (int index = 0; index < storagePlan.Length; index++)
        {
            storagePlan[index] = TPolicy.GetMomentStorageKind(optimizerVariant, parameterPlan[index]);
        }

        _ = OptimizerArrayAllocation.RequireLength((ulong)parameterPlan.Count, "state payload");
        _ = OptimizerArrayAllocation.RequireLength(cohortCount, "cohort product");
        for (int index = 0; index < parameterPlan.Count; index++)
        {
            TDescriptor descriptor = parameterPlan[index];
            _ = OptimizerArrayAllocation.RequireLength(descriptor.Shape.ElementCount, "moment tensor");
            if (storagePlan[index] == OptimizerMomentStorageKind.BlockwiseQ8)
            {
                _ = OptimizerArrayAllocation.RequireLength(
                    OptimizerMomentShape.GetScaleCount(descriptor.Shape),
                    "moment scale"
                );
            }
        }

        return storagePlan;
    }

    internal static OptimizerParameterMomentState[] CreateFreshMomentEntries<TDescriptor>(
        IReadOnlyList<TDescriptor> parameterPlan,
        ReadOnlySpan<OptimizerMomentStorageKind> storagePlan
    )
        where TDescriptor : IParameterShape
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        OptimizerParameterMomentState[] entries = OptimizerArrayAllocation.Allocate<OptimizerParameterMomentState>(
            (ulong)parameterPlan.Count,
            "state payload"
        );
        for (int index = 0; index < entries.Length; index++)
        {
            TDescriptor descriptor = parameterPlan[index];
            entries[index] = new OptimizerParameterMomentState(
                descriptor.Name,
                CreateFreshMoment(descriptor, OptimizerMomentKind.First, storagePlan[index]),
                CreateFreshMoment(descriptor, OptimizerMomentKind.Second, storagePlan[index])
            );
        }

        return entries;
    }

    private static OptimizerMomentStorage CreateFreshMoment<TDescriptor>(
        TDescriptor descriptor,
        OptimizerMomentKind momentKind,
        OptimizerMomentStorageKind storageKind
    )
        where TDescriptor : IParameterShape
    {
        return storageKind switch
        {
            OptimizerMomentStorageKind.Binary32 => Binary32MomentStorage.CreateFresh(descriptor.Shape),
            OptimizerMomentStorageKind.BlockwiseQ8 => BlockwiseQ8MomentStorage.CreateFresh(descriptor, momentKind),
            _ => throw new OptimizerException("Moment storage is outside the closed OPT-STATE-001 registry."),
        };
    }
}
