using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Tests.Kernels;
using OptimizedGraphEngine = Kamerton.Optimized.Engine.Graph.OptimizedGraphEngine<float>;

namespace Kamerton.Optimized.Tests.Graph;

/// <summary>Small complete GRAPH-001 parameter generations for composition tests.</summary>
internal static class OptimizedGraphTestContext
{
    internal static OptimizedGraphEngine CreateGraphEngine(ConfigurationRecord configuration)
    {
        return CreateGraphEngine(configuration, ValuesFor);
    }

    internal static OptimizedGraphEngine CreateGraphEngine(
        ConfigurationRecord configuration,
        Func<ParameterShapeDescriptor, float[]> valuesFor
    )
    {
        return CreateGraphEngine<float>(configuration, valuesFor);
    }

    internal static OptimizedGraphEngine<TStorage> CreateGraphEngine<TStorage>(
        ConfigurationRecord configuration,
        Func<ParameterShapeDescriptor, float[]> valuesFor
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(valuesFor);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        List<OptimizedParameterCandidate> candidates = [with(plan.Count)];
        foreach (ParameterShapeDescriptor descriptor in plan)
        {
            float[] values = valuesFor(descriptor);
            candidates.Add(
                new OptimizedParameterCandidate(
                    descriptor.Name,
                    OptimizedKernelTestContext.ContiguousView(values, descriptor.Shape.Dimensions.ToArray())
                )
            );
        }

        OptimizedParameterRegistry registry = OptimizedParameterRegistry.Create(configuration, candidates);
        return new OptimizedGraphEngine<TStorage>(configuration, registry);
    }

    internal static float[] ValuesFor(ParameterShapeDescriptor descriptor)
    {
        int length = checked((int)descriptor.Shape.ElementCount);
        float[] values = new float[length];
        if (descriptor.Kind == ParameterKind.NormalizationScale)
        {
            Array.Fill(values, 1.0F);
            return values;
        }

        if (
            descriptor.GraphRole
            is GraphParameterRole.InputProjectionWeight
                or GraphParameterRole.OutputProjectionWeight
        )
        {
            int rows = checked((int)descriptor.Shape[0]);
            int columns = checked((int)descriptor.Shape[1]);
            int diagonal = Math.Min(rows, columns);
            for (int index = 0; index < diagonal; index++)
            {
                values[checked((index * columns) + index)] = 1.0F;
            }

            return values;
        }

        if (descriptor.Kind == ParameterKind.Bias)
        {
            values[0] = 0.5F;
            if (values.Length > 1)
            {
                values[1] = -0.5F;
            }
        }

        return values;
    }
}
