using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Inventory;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Optimized.Optimizer.Reset;

/// <summary>Private reset result whose members are not publishable until completion.</summary>
internal readonly record struct NeuronResetTransitionResult(
    OptimizerStatePayload Payload,
    UpdateCohortAgeState CohortAges
);

/// <summary>Builds private parameter, moment, and cohort-product reset candidates.</summary>
internal static class NeuronResetTransition
{
    private const int BlockElementCount = (int)OptimizerParameterSemantics.BlockwiseQ8BlockSize;

    internal static NeuronResetTransitionResult Apply(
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

        NeuronResetSelectionIndex selectionIndex = NeuronResetSelectionIndex.Create(parameterPlan, slices);
        OptimizerParameterMomentState[] entries = OptimizerArrayAllocation.Allocate<OptimizerParameterMomentState>(
            (ulong)parameterPlan.Count,
            "neuron-reset state candidate"
        );
        float[] scratch = OptimizerArrayAllocation.Allocate<float>(
            BlockElementCount,
            "neuron-reset transition scratch"
        );
        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
            NeuronResetSelectionIndex.ParameterSelection selection = selectionIndex.ForParameter(parameterIndex);
            NeuronResetParameterStreaming.StreamParameter(
                parameters,
                transaction,
                parameterIndex,
                descriptor.Shape.ElementCount,
                selection,
                scratch
            );
            OptimizerParameterMomentState currentEntry = currentState.Payload[parameterIndex];
            entries[parameterIndex] = new OptimizerParameterMomentState(
                descriptor.Name,
                ResetMoment(descriptor, currentEntry.FirstMoment, OptimizerMomentKind.First, selection, scratch),
                ResetMoment(descriptor, currentEntry.SecondMoment, OptimizerMomentKind.Second, selection, scratch)
            );
        }

        OptimizerStatePayload payload = OptimizerStatePolicy.CreatePayload(
            parameterPlan,
            currentState.OptimizerVariant,
            entries
        );
        return new NeuronResetTransitionResult(
            payload,
            NeuronResetParameterStreaming.ResetCohortProducts(currentState.CohortAges, slices)
        );
    }

    private static OptimizerMomentStorage ResetMoment(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentStorage current,
        OptimizerMomentKind momentKind,
        NeuronResetSelectionIndex.ParameterSelection selection,
        float[] scratch
    )
    {
        return current switch
        {
            Binary32MomentStorage binary32 => ResetBinary32(descriptor, binary32, momentKind, selection),
            BlockwiseQ8MomentStorage q8 => ResetQ8(descriptor, q8, momentKind, selection, scratch),
            _ => throw new OptimizerException("Optimizer moment storage is outside the closed registry."),
        };
    }

    private static Binary32MomentStorage ResetBinary32(
        ParameterShapeDescriptor descriptor,
        Binary32MomentStorage current,
        OptimizerMomentKind momentKind,
        NeuronResetSelectionIndex.ParameterSelection selection
    )
    {
        float[] values = current.Values.ToArray();
        selection.ClearMomentValues(elementOffset: 0, values);
        return Binary32MomentStorage.CreateOwnedCandidate(descriptor.Shape, momentKind, values);
    }

    private static BlockwiseQ8MomentStorage ResetQ8(
        ParameterShapeDescriptor descriptor,
        BlockwiseQ8MomentStorage current,
        OptimizerMomentKind momentKind,
        NeuronResetSelectionIndex.ParameterSelection selection,
        float[] scratch
    )
    {
        byte[] codes = current.Codes.ToArray();
        float[] scales = current.Scales.ToArray();
        for (int blockNumber = 0; blockNumber < scales.Length; blockNumber++)
        {
            int blockStart = checked(blockNumber * BlockElementCount);
            int blockLength = Math.Min(BlockElementCount, codes.Length - blockStart);
            if (!selection.Overlaps(checked((ulong)blockStart), blockLength))
            {
                continue;
            }

            Span<float> logicalBlock = scratch.AsSpan(0, blockLength);
            OptimizerQ8MomentTraversal.DecodeBlock<OptimizerQ8Binary32Arithmetic>(current, blockNumber, logicalBlock);
            selection.ClearMomentValues(checked((ulong)blockStart), logicalBlock);
            scales[blockNumber] = OptimizerQ8MomentCodec.EncodeBlock(
                momentKind,
                logicalBlock,
                codes.AsSpan(blockStart, blockLength)
            );
        }

        return BlockwiseQ8MomentStorage.CreateOwnedCandidate(descriptor, momentKind, codes, scales);
    }
}
