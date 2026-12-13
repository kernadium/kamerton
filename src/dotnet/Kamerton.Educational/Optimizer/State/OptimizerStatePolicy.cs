using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.Reset;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Resets;
using NeuronResetMaterialRules = Kamerton.OptimizerSupport.Resets.ResetMaterialRules<Kamerton.Educational.Optimizer.OptimizerCohortLayout>;

namespace Kamerton.Educational.Optimizer.State;

/// <summary>
/// Educational rules bound into the family-shared optimizer-state, persistence, ledger and reset
/// types of Kamerton.OptimizerSupport. The type arguments of IOptimizerEngineBindings name what
/// this engine plugs in, and the shared bindings hand each remaining policy step to those types.
/// The members here are the rules in which the engines differ: the update-cohort count from the
/// compiled layout, the role-derived moment storage, the AdamW-variant payload and the sorted-map
/// neuron-reset-generation advance.
/// </summary>
internal readonly partial struct OptimizerStatePolicy
    : IOptimizerEngineBindings<
        ParameterShapePlan,
        ParameterShapeDescriptor,
        OptimizerStatePayload,
        OptimizerState,
        OptimizerParameterInventory,
        OptimizerCohortLayout,
        NeuronResetRequest,
        NeuronResetEventFactory,
        NeuronResetMaterialRules,
        NeuronResetCandidateCompletion,
        OptimizerStatePolicy
    >
{
    public static ulong CountCohorts(ParameterShapePlan parameterPlan)
    {
        return OptimizerCohortLayout.Create(parameterPlan).CohortCount;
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
        return OptimizerVariantContract.IsMuon(optimizerVariant)
            ? new OptimizerStatePayload(optimizerVariant, parameterPlan, entries)
            : AdamWVariant.From(optimizerVariant).CreatePayload(parameterPlan, entries);
    }

    public static NeuronResetGenerationEntry[] AdvanceEntries(
        IReadOnlyList<NeuronResetGenerationEntry> neuronResetGenerationEntries,
        ReadOnlySpan<NeuronCoordinate> coordinates
    )
    {
        return NeuronResetGenerationLedgerAdvance.Advance(neuronResetGenerationEntries, coordinates);
    }
}
