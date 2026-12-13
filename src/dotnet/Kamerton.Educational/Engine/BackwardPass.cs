using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;

namespace Kamerton.Educational.Engine;

/// <summary>Mandatory parameter gradients, separate from optional backward observations.</summary>
internal sealed class BackwardPass(
    ComputeParameterRegistry parameters,
    ValidatedExecutionConfiguration execution,
    IBackwardObserver observer
)
{
    private readonly Dictionary<string, TensorView> gradients = [with(StringComparer.Ordinal)];

    internal ComputeParameterRegistry Parameters { get; } = parameters;
    internal ValidatedExecutionConfiguration Execution { get; } = execution;
    internal IBackwardObserver Observer { get; } = observer;

    internal void Add(ParameterName name, TensorView gradient)
    {
        if (!gradients.TryAdd(name.CanonicalName, gradient))
        {
            throw new GradientRegistryException($"Graph backward duplicated gradient {name.CanonicalName}.");
        }
    }

    internal GradientRegistry Complete(ParameterRegistry masterParameters)
    {
        if (gradients.Count != masterParameters.Count)
        {
            throw new GradientRegistryException("Graph backward did not produce exactly one gradient per parameter.");
        }

        GradientRegistryCandidate[] ordered = new GradientRegistryCandidate[masterParameters.Count];
        for (int parameterIndex = 0; parameterIndex < ordered.Length; parameterIndex++)
        {
            ParameterRegistryEntry parameter = masterParameters[parameterIndex];
            if (!gradients.TryGetValue(parameter.Name.CanonicalName, out TensorView? gradient))
            {
                throw new GradientRegistryException($"Graph backward omitted gradient {parameter.Name.CanonicalName}.");
            }

            ordered[parameterIndex] = new GradientRegistryCandidate(parameter.Name, gradient);
        }

        // Frozen neurons still produce gradients: freezing belongs to the optimizer, not the graph.
        return GradientRegistry.Create(masterParameters, ordered);
    }
}
