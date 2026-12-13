using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetOperations;

internal static class NeuronResetOperationAssertions
{
    internal static ParameterShapeDescriptor Find(ParameterShapePlan plan, GraphParameterRole role)
    {
        for (int index = 0; index < plan.Count; index++)
        {
            if (plan[index].GraphRole == role)
            {
                return plan[index];
            }
        }

        throw new InvalidOperationException($"Missing test descriptor for {role}.");
    }

    internal static int FindIndex(ParameterShapePlan plan, GraphParameterRole role)
    {
        for (int index = 0; index < plan.Count; index++)
        {
            if (plan[index].GraphRole == role)
            {
                return index;
            }
        }

        throw new InvalidOperationException($"Missing test descriptor for {role}.");
    }

    internal static float[] ParameterValues(ParameterRegistry registry, int parameterIndex)
    {
        return registry[parameterIndex].Tensor.GetReadOnlyStorage<float>().ToArray();
    }

    internal static float[][] ParameterSnapshot(ParameterRegistry registry)
    {
        float[][] snapshot = new float[registry.Count][];
        for (int index = 0; index < snapshot.Length; index++)
        {
            snapshot[index] = ParameterValues(registry, index);
        }

        return snapshot;
    }

    internal static void AssertParameterSnapshot(ParameterRegistry registry, IReadOnlyList<float[]> expected)
    {
        Assert.Equal(expected.Count, registry.Count);
        for (int index = 0; index < expected.Count; index++)
        {
            Assert.Equal(expected[index], ParameterValues(registry, index));
        }
    }

    internal static void AssertResetParameterInventory(
        NeuronResetOperationFixture fixture,
        ParameterRegistry next,
        IReadOnlyList<NeuronResetEventSlice> eventSlices
    )
    {
        for (int parameterIndex = 0; parameterIndex < fixture.Plan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = fixture.Plan[parameterIndex];
            float[] expected = ParameterValues(fixture.Parameters, parameterIndex);
            foreach (NeuronResetEventSlice eventSlice in eventSlices)
            {
                if (descriptor.BlockOrdinal != eventSlice.BlockNumber)
                {
                    continue;
                }

                NeuronResetSelection selection = new(
                    eventSlice.BlockNumber,
                    eventSlice.IntermediateIndex,
                    eventSlice.UpdateCohortOrdinal,
                    eventSlice.NeuronResetGeneration
                );
                ApplyExpectedParameterSlice(descriptor, selection, expected);
            }

            float[] actual = ParameterValues(next, parameterIndex);
            Assert.Equal(ValueBits(expected), ValueBits(actual));
        }
    }

    internal static int[] ResetElementIndices(
        ParameterShapeDescriptor descriptor,
        IReadOnlyList<NeuronCoordinate> coordinates
    )
    {
        List<int> indices = [];
        foreach ((int blockNumber, int intermediateIndex) in coordinates)
        {
            if (descriptor.BlockOrdinal != blockNumber)
            {
                continue;
            }

            if (
                descriptor.GraphRole
                is GraphParameterRole.BlockUpProjectionWeight
                    or GraphParameterRole.BlockGateProjectionWeight
            )
            {
                int rowWidth = checked((int)descriptor.Shape[1]);
                int start = checked(intermediateIndex * rowWidth);
                for (int offset = 0; offset < rowWidth; offset++)
                {
                    indices.Add(start + offset);
                }
            }
            else if (descriptor.GraphRole == GraphParameterRole.BlockDownProjectionWeight)
            {
                int columnCount = checked((int)descriptor.Shape[1]);
                int rowCount = checked((int)descriptor.Shape[0]);
                for (int row = 0; row < rowCount; row++)
                {
                    indices.Add(checked((row * columnCount) + intermediateIndex));
                }
            }
        }

        return [.. indices];
    }

    private static void ApplyExpectedParameterSlice(
        ParameterShapeDescriptor descriptor,
        NeuronResetSelection selection,
        Span<float> expected
    )
    {
        ResetTestSliceKind? kind = descriptor.GraphRole switch
        {
            GraphParameterRole.BlockUpProjectionWeight => ResetTestSliceKind.Up,
            GraphParameterRole.BlockGateProjectionWeight => ResetTestSliceKind.Gate,
            GraphParameterRole.BlockDownProjectionWeight => ResetTestSliceKind.Down,
            _ => null,
        };
        if (kind is null)
        {
            return;
        }

        if (kind is ResetTestSliceKind.Up or ResetTestSliceKind.Gate)
        {
            int rowWidth = checked((int)descriptor.Shape[1]);
            float[] replacement = NeuronResetOperationTestData.SliceValues(selection, kind.Value, rowWidth);
            replacement.CopyTo(expected.Slice(checked(selection.IntermediateIndex * rowWidth), rowWidth));
            return;
        }

        int rowCount = checked((int)descriptor.Shape[0]);
        int columnCount = checked((int)descriptor.Shape[1]);
        float[] column = NeuronResetOperationTestData.SliceValues(selection, kind.Value, rowCount);
        for (int row = 0; row < rowCount; row++)
        {
            expected[checked((row * columnCount) + selection.IntermediateIndex)] = column[row];
        }
    }

    private static uint[] ValueBits(ReadOnlySpan<float> values)
    {
        uint[] bits = new uint[values.Length];
        for (int index = 0; index < bits.Length; index++)
        {
            bits[index] = unchecked((uint)BitConverter.SingleToInt32Bits(values[index]));
        }

        return bits;
    }
}
