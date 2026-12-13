using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.RandomNumberGeneration;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Educational.Engine.Parameter;

/// <summary>Materializes one complete PRNG-001 initial parameter generation atomically.</summary>
internal static class ParameterInitializer
{
    internal static ParameterRegistry Initialize(
        ModelConfiguration modelConfiguration,
        AuthenticatedInitializationInput initializationInput,
        INormalMath normalMath
    )
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        ArgumentNullException.ThrowIfNull(initializationInput);
        ArgumentNullException.ThrowIfNull(normalMath);
        ParameterShapePlan plan = ParameterShapePlan.Create(modelConfiguration);
        InitialMatrixCandidate[] matrices = new InitialMatrixCandidate[plan.MatrixCount];
        for (int matrixIndex = 0; matrixIndex < matrices.Length; matrixIndex++)
        {
            ParameterShapeDescriptor descriptor = plan.GetMatrixDescriptor(matrixIndex);
            ulong randomMatrixOrdinal = ParameterInitializationAddress.GetRandomMatrixOrdinal(
                modelConfiguration,
                descriptor
            );
            float scale = ParameterInitializationScale.GetEffectiveScale(modelConfiguration, descriptor);
            float[] values = Allocate(descriptor.Shape.ElementCount);
            for (int elementIndex = 0; elementIndex < values.Length; elementIndex++)
            {
                float normal = NormalSampler.Convert(
                    initializationInput.ParameterSeed,
                    randomMatrixOrdinal,
                    checked((ulong)elementIndex),
                    normalMath
                );
                values[elementIndex] = normal * scale;
            }

            TensorView tensor = TensorView.AdmitContiguous(values, descriptor.Shape, ElementDType.Binary32);
            matrices[matrixIndex] = new InitialMatrixCandidate(descriptor.Name, tensor);
        }

        return ParameterRegistry.CreateInitial(modelConfiguration, matrices);
    }

    private static float[] Allocate(ulong elementCount)
    {
        try
        {
            int length = checked((int)elementCount);
            return length <= Array.MaxLength ? new float[length] : throw new OverflowException();
        }
        catch (OverflowException error)
        {
            throw new ParameterRegistryException(
                "Initial parameter tensor cannot be represented by this engine.",
                error
            );
        }
    }
}
