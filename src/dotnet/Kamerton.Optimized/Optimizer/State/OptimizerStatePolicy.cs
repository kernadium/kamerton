using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.NeuronResetGenerationLedgers;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Inventory;
using Kamerton.OptimizerSupport.Resets;

namespace Kamerton.Optimized.Optimizer.State;

/// <summary>
/// Optimized rules bound into the family-shared optimizer-state, persistence, ledger and reset
/// types of Kamerton.OptimizerSupport. The type arguments of IOptimizerEngineBindings name what
/// this engine plugs in, and the shared bindings hand each remaining policy step to those types.
/// The members here are the rules in which the engines differ: the allocation-free update-cohort
/// count, the role-derived moment storage, the closed AdamW32 and hybrid payload subtypes and the
/// linear-merge neuron-reset-generation advance.
/// </summary>
internal readonly struct OptimizerStatePolicy
    : IOptimizerEngineBindings<
        ParameterShapePlan,
        ParameterShapeDescriptor,
        OptimizerStatePayload,
        OptimizerState,
        OptimizerParameterInventory,
        OptimizerCohortLayout,
        NeuronResetRequest,
        NeuronResetEventFactory,
        ResetMaterialRules<OptimizerCohortLayout>,
        NeuronResetCandidateCompletion,
        OptimizerStatePolicy
    >
{
    public static ulong CountCohorts(ParameterShapePlan parameterPlan)
    {
        return OptimizerCohortLayout.CountCohorts(parameterPlan);
    }

    public static OptimizerMomentStorageKind GetMomentStorageKind(
        OptimizerVariant variant,
        ParameterShapeDescriptor descriptor
    )
    {
        return OptimizerParameterSemantics.GetMomentStorageKind(variant, descriptor);
    }

    public static OptimizerStatePayload CreatePayload(
        ParameterShapePlan parameterPlan,
        OptimizerVariant optimizerVariant,
        OptimizerParameterMomentState[] entries
    )
    {
        return optimizerVariant switch
        {
            OptimizerVariant.AdamW32 => new AdamW32StatePayload(parameterPlan, entries),
            OptimizerVariant.HybridBlockwiseAdamW8Bit => new HybridBlockwiseAdamW8BitStatePayload(
                parameterPlan,
                entries
            ),
            _ => throw new OptimizerException("Optimizer variant is outside the closed OPT-STATE-001 registry."),
        };
    }

    public static NeuronResetGenerationEntry[] AdvanceEntries(
        IReadOnlyList<NeuronResetGenerationEntry> neuronResetGenerationEntries,
        ReadOnlySpan<NeuronCoordinate> coordinates
    )
    {
        return NeuronResetGenerationLedgerMerge.Advance(neuronResetGenerationEntries, coordinates);
    }
}
