using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.CompletedResetPostconditions;

/// <summary>The completed-reset rules that read this engine's own parameter descriptor.</summary>
internal static class CompletedResetParameterRules
{
    internal static bool[] SelectedElements(
        ParameterShapeDescriptor descriptor,
        IReadOnlyList<CompletedResetEventSliceSnapshot> slices
    )
    {
        bool[] selected = new bool[checked((int)descriptor.Shape.ElementCount)];
        foreach (CompletedResetEventSliceSnapshot slice in slices)
        {
            if (descriptor.BlockOrdinal != slice.BlockNumber)
            {
                continue;
            }

            if (
                descriptor.GraphRole
                is GraphParameterRole.BlockUpProjectionWeight
                    or GraphParameterRole.BlockGateProjectionWeight
            )
            {
                int width = checked((int)descriptor.Shape[1]);
                int start = checked(slice.IntermediateIndex * width);
                selected.AsSpan(start, width).Fill(true);
            }
            else if (descriptor.GraphRole == GraphParameterRole.BlockDownProjectionWeight)
            {
                int rows = checked((int)descriptor.Shape[0]);
                int columns = checked((int)descriptor.Shape[1]);
                for (int row = 0; row < rows; row++)
                {
                    selected[checked((row * columns) + slice.IntermediateIndex)] = true;
                }
            }
        }

        return selected;
    }
}
