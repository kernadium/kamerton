using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Runner.Executions;

/// <summary>Read-only primary parameter generation; this is not an optimizer checkpoint.</summary>
public sealed class OptimizedExecutionSnapshot
{
    internal OptimizedExecutionSnapshot(
        OptimizedParameterRegistry parameters,
        ulong? updateCount,
        string? sourceStateConfigurationSha256
    )
    {
        ParameterGenerationId = parameters.ParameterGenerationId;
        UpdateCount = updateCount;
        SourceStateConfigurationSha256 = sourceStateConfigurationSha256;
        Dictionary<string, FloatTensor> tensors = [with(StringComparer.Ordinal)];
        foreach (OptimizedParameterEntry entry in parameters)
        {
            tensors.Add(entry.Name.CanonicalName, entry.Tensor.BindDirectBinary32("Native parameter snapshot"));
        }

        Parameters = new ReadOnlyDictionary<string, FloatTensor>(tensors);
    }

    /// <summary>Gets the committed transaction generation, distinct from primary parameter content identity.</summary>
    public ParameterGenerationId ParameterGenerationId { get; }

    /// <summary>Gets the diagnostic update count, or null for graph-only execution; never age authority.</summary>
    public ulong? UpdateCount { get; }

    /// <summary>
    /// Gets the authenticated producing configuration of the state consumed by this operation, or null for a graph.
    /// </summary>
    public string? SourceStateConfigurationSha256 { get; }

    /// <summary>Gets immutable fp32 tensors by canonical name without copying their storage.</summary>
    public IReadOnlyDictionary<string, FloatTensor<float>> Parameters { get; }
}
