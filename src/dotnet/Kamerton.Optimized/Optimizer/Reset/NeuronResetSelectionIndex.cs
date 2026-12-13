using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Optimized.Optimizer.Reset;

/// <summary>Compiles authenticated reset slices into sparse per-parameter access plans.</summary>
internal sealed partial class NeuronResetSelectionIndex
{
    private readonly ParameterSelection[] parameterSelections;

    private NeuronResetSelectionIndex(ParameterSelection[] parameterSelections)
    {
        this.parameterSelections = parameterSelections;
    }

    internal static NeuronResetSelectionIndex Create(
        ParameterShapePlan parameterPlan,
        IReadOnlyList<AuthenticatedNeuronResetSlice> slices
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(slices);
        if (slices.Count == 0)
        {
            throw new OptimizerException("Authenticated reset slices must be nonempty.");
        }

        AuthenticatedNeuronResetSlice[] orderedSlices = CaptureOrderedSlices(slices);
        OptimizerCohortLayout cohortLayout = OptimizerCohortLayout.Create(parameterPlan);
        (int[] firstSliceByBlock, int[] sliceCountByBlock) = CompileBlockSliceRanges(
            orderedSlices,
            cohortLayout.BlockCount
        );

        ParameterSelection[] selections = new ParameterSelection[parameterPlan.Count];
        for (int parameterIndex = 0; parameterIndex < selections.Length; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
            if (descriptor.BlockOrdinal is not int blockNumber || firstSliceByBlock[blockNumber] < 0)
            {
                selections[parameterIndex] = ParameterSelection.Empty;
                continue;
            }

            selections[parameterIndex] = descriptor.GraphRole switch
            {
                GraphParameterRole.BlockUpProjectionWeight => ParameterSelection.Create(
                    orderedSlices,
                    firstSliceByBlock[blockNumber],
                    sliceCountByBlock[blockNumber],
                    SelectionGeometry.UpProjectionRow,
                    descriptor.Shape[1]
                ),
                GraphParameterRole.BlockGateProjectionWeight => ParameterSelection.Create(
                    orderedSlices,
                    firstSliceByBlock[blockNumber],
                    sliceCountByBlock[blockNumber],
                    SelectionGeometry.GateProjectionRow,
                    descriptor.Shape[1]
                ),
                GraphParameterRole.BlockDownProjectionWeight => ParameterSelection.Create(
                    orderedSlices,
                    firstSliceByBlock[blockNumber],
                    sliceCountByBlock[blockNumber],
                    SelectionGeometry.DownProjectionColumn,
                    descriptor.Shape[1]
                ),
                _ => ParameterSelection.Empty,
            };
        }

        return new NeuronResetSelectionIndex(selections);
    }

    internal ParameterSelection ForParameter(int parameterIndex)
    {
        return parameterSelections[parameterIndex];
    }

    private static (int[] FirstSliceByBlock, int[] SliceCountByBlock) CompileBlockSliceRanges(
        ReadOnlySpan<AuthenticatedNeuronResetSlice> orderedSlices,
        int blockCount
    )
    {
        int[] firstSliceByBlock = new int[blockCount];
        int[] sliceCountByBlock = new int[blockCount];
        Array.Fill(firstSliceByBlock, -1);
        for (int sliceIndex = 0; sliceIndex < orderedSlices.Length; sliceIndex++)
        {
            int blockNumber = orderedSlices[sliceIndex].Selection.BlockNumber;
            if ((uint)blockNumber >= (uint)blockCount)
            {
                throw new OptimizerException("Authenticated reset slice block is outside the parameter plan.");
            }

            if (firstSliceByBlock[blockNumber] < 0)
            {
                firstSliceByBlock[blockNumber] = sliceIndex;
            }

            sliceCountByBlock[blockNumber]++;
        }

        return (firstSliceByBlock, sliceCountByBlock);
    }

    private static AuthenticatedNeuronResetSlice[] CaptureOrderedSlices(
        IReadOnlyList<AuthenticatedNeuronResetSlice> source
    )
    {
        AuthenticatedNeuronResetSlice[] captured = new AuthenticatedNeuronResetSlice[source.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = source[index] ?? throw new OptimizerException("Authenticated reset slice is missing.");
        }

        Array.Sort(captured, static (left, right) => Compare(left.Selection, right.Selection));
        for (int index = 1; index < captured.Length; index++)
        {
            if (Compare(captured[index - 1].Selection, captured[index].Selection) == 0)
            {
                throw new OptimizerException("Authenticated reset slices contain a duplicate coordinate.");
            }
        }

        return captured;
    }

    private static int Compare(NeuronResetSelection left, NeuronResetSelection right)
    {
        int blockComparison = left.BlockNumber.CompareTo(right.BlockNumber);
        return blockComparison != 0 ? blockComparison : left.IntermediateIndex.CompareTo(right.IntermediateIndex);
    }
}
