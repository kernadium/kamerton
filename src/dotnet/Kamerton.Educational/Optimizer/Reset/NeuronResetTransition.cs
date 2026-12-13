using System;
using System.Collections.Generic;
using Kamerton.Educational.Optimizer.Moments;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Reset;
using Kamerton.OptimizerSupport.Resets;

namespace Kamerton.Educational.Optimizer.Reset;

/// <summary>Builds private parameter, moment, and cohort-product reset candidates.</summary>
internal static class NeuronResetTransition
{
    private const int BlockElementCount = (int)OptimizerParameterSemantics.BlockwiseQ8BlockSize;

    internal static (OptimizerStatePayload Payload, UpdateCohortAgeState CohortAges) Apply(
        ParameterShapePlan parameterPlan,
        OptimizerParameterInventory parameters,
        OptimizerState currentState,
        IReadOnlyList<AuthenticatedNeuronResetSlice> slices,
        IOptimizerParameterUpdateTransaction transaction
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(parameters);
        ArgumentNullException.ThrowIfNull(currentState);
        ArgumentNullException.ThrowIfNull(slices);
        ArgumentNullException.ThrowIfNull(transaction);
        NeuronResetSelectionIndex selectionIndex = NeuronResetSelectionIndex.Create(slices);
        OptimizerParameterMomentState[] entries = OptimizerArrayAllocation.Allocate<OptimizerParameterMomentState>(
            (ulong)parameterPlan.Count,
            "neuron-reset state candidate"
        );
        float[] parameterScratch = new float[BlockElementCount];
        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
            // Streams the parameter in 256-element blocks through the transaction, invoking
            // EducationalBlockReplacer on each block to overwrite selected neuron slices.
            NeuronResetParameterStreaming.StreamParameter(
                parameters,
                transaction,
                parameterIndex,
                descriptor.Shape.ElementCount,
                new EducationalBlockReplacer(descriptor, selectionIndex),
                parameterScratch
            );
            OptimizerParameterMomentState currentEntry = currentState.Payload[parameterIndex];
            entries[parameterIndex] = !currentEntry.HasSecondMoment
                ? MuonMomentumReset.Apply(descriptor, currentEntry, selectionIndex)
                : ParameterMoments
                    .From(currentEntry, "Optimizer moment storage is outside the closed registry.")
                    .Reset(descriptor, selectionIndex);
        }

        OptimizerStatePayload payload = new(currentState.OptimizerVariant, parameterPlan, entries);
        return (payload, NeuronResetParameterStreaming.ResetCohortProducts(currentState.CohortAges, slices));
    }

    private readonly struct EducationalBlockReplacer(
        ParameterShapeDescriptor descriptor,
        NeuronResetSelectionIndex selectionIndex
    ) : INeuronResetParameterBlockReplacer
    {
        public void ApplyReplacements(ulong elementOffset, Span<float> block)
        {
            for (int blockOffset = 0; blockOffset < block.Length; blockOffset++)
            {
                ulong elementNumber = checked(elementOffset + (ulong)blockOffset);
                if (selectionIndex.TryGetReplacement(descriptor, elementNumber, out float replacement))
                {
                    block[blockOffset] = replacement;
                }
            }
        }
    }
}
