using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Engine.Parameter;

internal sealed partial class ParameterRegistry
{
    /// <summary>
    /// Captures complete caller-supplied FP32 primaries without initialization or optimizer restoration.
    /// </summary>
    internal static ParameterRegistry Capture(
        ModelConfiguration configuration,
        IReadOnlyDictionary<string, TensorView> parameters
    )
    {
        ArgumentNullException.ThrowIfNull(parameters);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
        // Actual supplied keys are captured under ordinal equality, independently of the caller's comparer.
        Dictionary<string, TensorView> captured = new(parameters, StringComparer.Ordinal);
        if (captured.Count != plan.Count)
        {
            throw new ParameterRegistryException("Caller parameters must cover the complete canonical registry.");
        }

        ParameterRegistryEntry[] entries = new ParameterRegistryEntry[plan.Count];
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor expected = plan[parameterIndex];
            if (!captured.TryGetValue(expected.Name.CanonicalName, out TensorView? tensor) || tensor is null)
            {
                throw new ParameterRegistryException($"Caller parameters omitted {expected.Name.CanonicalName}.");
            }

            if (!expected.Shape.Equals(tensor.Shape) || tensor.ElementDType != ElementDType.Binary32)
            {
                throw new ParameterRegistryException("Caller parameter shape or dtype does not match the FP32 plan.");
            }

            float[] ownedValues = tensor.Shape.Rank == 2 ? CopyMatrix(tensor) : CopyVector(tensor);
            ValidateFiniteOwnedValues(ownedValues, expected.Name.CanonicalName);
            entries[parameterIndex] = new ParameterRegistryEntry(
                expected.Name,
                TensorView.AdmitContiguous(ownedValues, expected.Shape, ElementDType.Binary32)
            );
        }

        return CreateUpdated(entries);
    }

    private static float[] CopyVector(TensorView source)
    {
        float[] owned = Allocate(source.Shape.ElementCount);
        Span<ulong> indices = stackalloc ulong[1];
        for (int elementIndex = 0; elementIndex < owned.Length; elementIndex++)
        {
            indices[0] = checked((ulong)elementIndex);
            owned[elementIndex] = source.ReadValue<float>(indices);
        }

        return owned;
    }
}
