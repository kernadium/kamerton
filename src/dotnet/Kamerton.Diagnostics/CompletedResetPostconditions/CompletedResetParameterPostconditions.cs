using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;
using static Kamerton.Diagnostics.CompletedResetPostconditions.CompletedResetParameterRules;

namespace Kamerton.Diagnostics.CompletedResetPostconditions;

internal static class CompletedResetParameterPostconditions
{
    internal static void Require(
        CompletedResetValidationContext context,
        ParameterShapePlan parameterPlan,
        IReadOnlyList<CompletedResetMaterialSlice> authenticatedMaterial
    )
    {
        RequireUntouchedElements(context, parameterPlan);
        RequireSelectedSlices(context, parameterPlan, authenticatedMaterial);
    }

    private static void RequireUntouchedElements(
        CompletedResetValidationContext context,
        ParameterShapePlan parameterPlan
    )
    {
        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
            IReadOnlyList<int> before = context.Before.Parameters[parameterIndex].Parameter.Bits;
            IReadOnlyList<int> after = context.After.Parameters[parameterIndex].Parameter.Bits;
            bool[] selected = SelectedElements(descriptor, context.ResetEvent.SelectedSlices);
            for (int elementIndex = 0; elementIndex < selected.Length; elementIndex++)
            {
                if (!selected[elementIndex] && before[elementIndex] != after[elementIndex])
                {
                    throw Failure(
                        CompletedResetValidationRule.UntouchedParameter,
                        "An unselected parameter element changed during reset."
                    );
                }
            }
        }
    }

    private static void RequireSelectedSlices(
        CompletedResetValidationContext context,
        ParameterShapePlan parameterPlan,
        IReadOnlyList<CompletedResetMaterialSlice> authenticatedMaterial
    )
    {
        for (int sliceIndex = 0; sliceIndex < context.ResetEvent.SelectedSlices.Count; sliceIndex++)
        {
            CompletedResetEventSliceSnapshot slice = context.ResetEvent.SelectedSlices[sliceIndex];
            CompletedResetMaterialSlice material = authenticatedMaterial[sliceIndex];
            RequireSlice(
                context.After,
                parameterPlan,
                slice,
                GraphParameterRole.BlockUpProjectionWeight,
                material.UpProjectionRow
            );
            RequireSlice(
                context.After,
                parameterPlan,
                slice,
                GraphParameterRole.BlockGateProjectionWeight,
                material.GateProjectionRow
            );
            RequireSlice(
                context.After,
                parameterPlan,
                slice,
                GraphParameterRole.BlockDownProjectionWeight,
                material.DownProjectionColumn
            );
        }
    }

    private static void RequireSlice(
        CompletedResetStateSnapshot snapshot,
        ParameterShapePlan parameterPlan,
        CompletedResetEventSliceSnapshot slice,
        GraphParameterRole role,
        CompletedResetBinary32Payload expectedValues
    )
    {
        int parameterIndex = FindParameter(parameterPlan, role, slice.BlockNumber);
        ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
        IReadOnlyList<int> actual = snapshot.Parameters[parameterIndex].Parameter.Bits;
        int[] selected = SelectSlice(descriptor, actual, slice.IntermediateIndex, role);
        if (!EqualBits(expectedValues.Bits, selected))
        {
            throw Failure(
                CompletedResetValidationRule.SelectedParameterMaterial,
                "Post-reset parameter slice differs from authenticated deterministic material."
            );
        }
    }

    private static int[] SelectSlice(
        ParameterShapeDescriptor descriptor,
        IReadOnlyList<int> values,
        int intermediateIndex,
        GraphParameterRole role
    )
    {
        if (role is GraphParameterRole.BlockUpProjectionWeight or GraphParameterRole.BlockGateProjectionWeight)
        {
            int width = checked((int)descriptor.Shape[1]);
            int[] selected = new int[width];
            int start = checked(intermediateIndex * width);
            for (int index = 0; index < width; index++)
            {
                selected[index] = values[start + index];
            }

            return selected;
        }

        int rows = checked((int)descriptor.Shape[0]);
        int columns = checked((int)descriptor.Shape[1]);
        int[] column = new int[rows];
        for (int row = 0; row < rows; row++)
        {
            column[row] = values[checked((row * columns) + intermediateIndex)];
        }

        return column;
    }
}
