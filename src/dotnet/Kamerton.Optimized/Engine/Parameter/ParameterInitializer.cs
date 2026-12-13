using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.RandomNumberGeneration;
using Kamerton.RandomNumberGeneration;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Engine.Parameter;

/// <summary>Materializes one complete dotnet_optimized PRNG-001 parameter generation atomically.</summary>
internal static class ParameterInitializer
{
    internal static OptimizedParameterRegistry Initialize(
        ConfigurationRecord configuration,
        AuthenticatedInitializationInput initializationInput,
        INormalMath normalMath,
        Func<MaterializationLimit?>? queryLimit = null
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(initializationInput);
        ArgumentNullException.ThrowIfNull(normalMath);
        ParameterMaterializationBudget.RequireInitialization(
            configuration.ModelConfiguration,
            (queryLimit ?? (() => MaterializationCapacity.HostLimit()))()
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        List<OptimizedParameterCandidate> candidates = [with(plan.Count)];
        foreach (ParameterShapeDescriptor descriptor in plan)
        {
            float[] values = FloatTensor.Allocate(
                descriptor.Shape,
                $"Initial parameter {descriptor.Name.CanonicalName}"
            );
            Populate(configuration, initializationInput, descriptor, values, normalMath);
            FloatTensor tensor = FloatTensor.TakeOwnership(
                values,
                descriptor.Shape,
                $"Initial parameter {descriptor.Name.CanonicalName}"
            );
            candidates.Add(new OptimizedParameterCandidate(descriptor.Name, TensorViewBinding.Create(tensor)));
        }

        return OptimizedParameterRegistry.Create(configuration, candidates);
    }

    private static void Populate(
        ConfigurationRecord configuration,
        AuthenticatedInitializationInput initializationInput,
        ParameterShapeDescriptor descriptor,
        float[] values,
        INormalMath normalMath
    )
    {
        switch (descriptor.Kind)
        {
            case ParameterKind.MatrixWeight:
                PopulateMatrix(configuration, initializationInput, descriptor, values, normalMath);
                break;
            case ParameterKind.NormalizationScale:
                Array.Fill(values, 1.0F);
                break;
            case ParameterKind.Bias:
                break;
            default:
                throw new ArgumentException("Parameter descriptor has an unknown storage kind.", nameof(descriptor));
        }
    }

    private static void PopulateMatrix(
        ConfigurationRecord configuration,
        AuthenticatedInitializationInput initializationInput,
        ParameterShapeDescriptor descriptor,
        float[] values,
        INormalMath normalMath
    )
    {
        ulong randomMatrixOrdinal = ParameterInitializationAddress.GetRandomMatrixOrdinal(
            configuration.ModelConfiguration,
            descriptor
        );
        float scale = ParameterInitializationScale.GetEffectiveScale(configuration.ModelConfiguration, descriptor);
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
    }
}
