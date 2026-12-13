using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.RandomNumberGeneration;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Optimized.Engine;

/// <summary>Materializes dotnet_optimized-owned reset rows/columns from the frozen role and address rules.</summary>
internal static class NeuronResetWeightMaterializer
{
    internal static float[] MaterializeSlice(
        ModelConfiguration model,
        ulong parameterSeed,
        ParameterShapeDescriptor descriptor,
        int intermediateIndex,
        int generation,
        INormalMath normalMath
    )
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(normalMath);
        if (intermediateIndex < 0 || intermediateIndex >= model.IntermediateWidth)
        {
            throw new RandomInputException("Reset unit is outside the model.", nameof(intermediateIndex));
        }

        bool column = descriptor.GraphRole switch
        {
            GraphParameterRole.BlockUpProjectionWeight or GraphParameterRole.BlockGateProjectionWeight => false,
            GraphParameterRole.BlockDownProjectionWeight => true,
            _ => throw new RandomInputException("Only block projection weights may be reset.", nameof(descriptor)),
        };
        ulong matrix = ParameterInitializationAddress.GetRandomMatrixOrdinal(model, descriptor);
        _ = NormalSampler.ResetAddress(generation, matrix, 0UL, 0U);
        float scale = ParameterInitializationScale.GetEffectiveScale(model, descriptor);
        float[] values = new float[model.ModelWidth];
        for (int index = 0; index < values.Length; index++)
        {
            ulong element = column
                ? checked(((ulong)index * (ulong)model.IntermediateWidth) + (ulong)intermediateIndex)
                : checked(((ulong)intermediateIndex * (ulong)model.ModelWidth) + (ulong)index);
            values[index] = NormalSampler.ConvertReset(parameterSeed, generation, matrix, element, normalMath) * scale;
        }

        return values;
    }
}
