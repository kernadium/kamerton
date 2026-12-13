using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.OptimizerSupport.Resets;

/// <summary>Indexes authenticated reset slices by their block and intermediate coordinate.</summary>
internal sealed class NeuronResetSelectionIndex
{
    private readonly Dictionary<int, Dictionary<int, AuthenticatedNeuronResetSlice>> byBlock;

    private NeuronResetSelectionIndex(Dictionary<int, Dictionary<int, AuthenticatedNeuronResetSlice>> byBlock)
    {
        this.byBlock = byBlock;
    }

    internal static NeuronResetSelectionIndex Create(IReadOnlyList<AuthenticatedNeuronResetSlice> slices)
    {
        ArgumentNullException.ThrowIfNull(slices);
        if (slices.Count == 0)
        {
            throw new OptimizerException("Authenticated reset slices must be nonempty.");
        }

        Dictionary<int, Dictionary<int, AuthenticatedNeuronResetSlice>> index = [];
        foreach (AuthenticatedNeuronResetSlice slice in slices)
        {
            NeuronResetSelection selection = slice.Selection;
            if (!index.TryGetValue(selection.BlockNumber, out Dictionary<int, AuthenticatedNeuronResetSlice>? block))
            {
                block = [];
                index.Add(selection.BlockNumber, block);
            }

            if (!block.TryAdd(selection.IntermediateIndex, slice))
            {
                throw new OptimizerException("Authenticated reset slices contain a duplicate coordinate.");
            }
        }

        return new NeuronResetSelectionIndex(index);
    }

    internal bool TryGetReplacement(ParameterShapeDescriptor descriptor, ulong elementNumber, out float replacement)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        replacement = 0.0F;
        if (
            descriptor.BlockOrdinal is not int blockNumber
            || !byBlock.TryGetValue(blockNumber, out Dictionary<int, AuthenticatedNeuronResetSlice>? block)
        )
        {
            return false;
        }

        if (
            !TryResolveSliceCoordinate(descriptor, elementNumber, out ulong intermediateIndex, out ulong sliceIndex)
            || intermediateIndex > int.MaxValue
            || !block.TryGetValue(checked((int)intermediateIndex), out AuthenticatedNeuronResetSlice? slice)
        )
        {
            return false;
        }

        int valueIndex = checked((int)sliceIndex);
        replacement = descriptor.GraphRole switch
        {
            GraphParameterRole.BlockUpProjectionWeight => slice.UpProjectionRow[valueIndex],
            GraphParameterRole.BlockGateProjectionWeight => slice.GateProjectionRow[valueIndex],
            GraphParameterRole.BlockDownProjectionWeight => slice.DownProjectionColumn[valueIndex],
            _ => throw new OptimizerException("Resettable parameter role changed during lookup."),
        };
        return true;
    }

    private static bool TryResolveSliceCoordinate(
        ParameterShapeDescriptor descriptor,
        ulong elementNumber,
        out ulong intermediateIndex,
        out ulong sliceIndex
    )
    {
        switch (descriptor.GraphRole)
        {
            case GraphParameterRole.BlockUpProjectionWeight:
            case GraphParameterRole.BlockGateProjectionWeight:
                intermediateIndex = elementNumber / descriptor.Shape[1];
                sliceIndex = elementNumber % descriptor.Shape[1];
                return true;
            case GraphParameterRole.BlockDownProjectionWeight:
                intermediateIndex = elementNumber % descriptor.Shape[1];
                sliceIndex = elementNumber / descriptor.Shape[1];
                return true;
            default:
                intermediateIndex = 0UL;
                sliceIndex = 0UL;
                return false;
        }
    }
}
