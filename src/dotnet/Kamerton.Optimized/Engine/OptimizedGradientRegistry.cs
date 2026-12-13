using System;
using System.Collections;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels.Kernel;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Engine;

/// <summary>One immutable canonical-name binding to a fresh fp32 gradient.</summary>
internal sealed record OptimizedGradientEntry(ParameterName Name, FloatTensor Tensor);

/// <summary>Complete dotnet_optimized gradients in exact source-parameter order.</summary>
internal sealed class OptimizedGradientRegistry : IReadOnlyList<OptimizedGradientEntry>
{
    private readonly OptimizedGradientEntry[] entries;
    private readonly Dictionary<string, int> indicesByName;

    private OptimizedGradientRegistry(OptimizedGradientEntry[] entries, OptimizedParameterRegistry sourceParameters)
    {
        this.entries = entries;
        SourceParameters = sourceParameters;
        indicesByName = new Dictionary<string, int>(entries.Length, StringComparer.Ordinal);
        for (int index = 0; index < entries.Length; index++)
        {
            indicesByName.Add(entries[index].Name.CanonicalName, index);
        }
    }

    public int Count => entries.Length;

    public OptimizedGradientEntry this[int index] => entries[index];

    internal OptimizedParameterRegistry SourceParameters { get; }

    internal ParameterGenerationId SourceParameterGenerationId => SourceParameters.ParameterGenerationId;

    internal static OptimizedGradientRegistry Create(
        OptimizedParameterRegistry parameters,
        IReadOnlyDictionary<string, FloatTensor> gradients
    )
    {
        return CreateCore(parameters, gradients, verifyFinite: true);
    }

    /// <summary>Binds gradient tensors that already passed finite validation during graph backward ownership.</summary>
    internal static OptimizedGradientRegistry CreateFromValidated(
        OptimizedParameterRegistry parameters,
        IReadOnlyDictionary<string, FloatTensor> gradients
    )
    {
        return CreateCore(parameters, gradients, verifyFinite: false);
    }

    private static OptimizedGradientRegistry CreateCore(
        OptimizedParameterRegistry parameters,
        IReadOnlyDictionary<string, FloatTensor> gradients,
        bool verifyFinite
    )
    {
        ArgumentNullException.ThrowIfNull(parameters);
        ArgumentNullException.ThrowIfNull(gradients);
        if (gradients.Count != parameters.Count)
        {
            throw new ArgumentException(
                "Graph backward must produce exactly one gradient per parameter.",
                nameof(gradients)
            );
        }

        OptimizedGradientEntry[] entries = new OptimizedGradientEntry[parameters.Count];
        for (int index = 0; index < entries.Length; index++)
        {
            OptimizedParameterEntry parameter = parameters[index];
            if (!gradients.TryGetValue(parameter.Name.CanonicalName, out FloatTensor? gradient))
            {
                throw new ArgumentException(
                    $"Graph backward omitted {parameter.Name.CanonicalName}.",
                    nameof(gradients)
                );
            }

            if (gradient.Shape != parameter.Tensor.Descriptor.Shape)
            {
                throw new ArgumentException(
                    $"Gradient shape differs for {parameter.Name.CanonicalName}.",
                    nameof(gradients)
                );
            }

            if (verifyFinite)
            {
                KernelGuard.RequireFinite(gradient, $"Gradient {parameter.Name.CanonicalName}");
            }

            entries[index] = new OptimizedGradientEntry(parameter.Name, gradient);
        }

        return new OptimizedGradientRegistry(entries, parameters);
    }

    internal FloatTensor Get(string canonicalName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(canonicalName);
        return indicesByName.TryGetValue(canonicalName, out int index)
            ? entries[index].Tensor
            : throw new KeyNotFoundException($"Gradient registry does not contain {canonicalName}.");
    }

    public IEnumerator<OptimizedGradientEntry> GetEnumerator()
    {
        return ((IEnumerable<OptimizedGradientEntry>)entries).GetEnumerator();
    }

    IEnumerator IEnumerable.GetEnumerator()
    {
        return entries.GetEnumerator();
    }
}
