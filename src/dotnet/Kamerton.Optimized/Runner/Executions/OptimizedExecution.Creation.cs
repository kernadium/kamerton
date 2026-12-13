using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Capability;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.KernelSet;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Runner.Executions;

/// <summary>Typed native factories reusing exact configuration, initialization and registry admission.</summary>
public static partial class OptimizedExecution
{
    /// <summary>
    /// Queries this engine's current capability decisions before creating any typed graph or optimizer owner.
    /// </summary>
    /// <param name="executionConfiguration">
    /// An exact existing optimized execution configuration; no profile substitution is performed.
    /// </param>
    /// <remarks>
    /// Runs the existing SIMD/scalar observations, not a benchmark or artifact-backed conformance certificate.
    /// </remarks>
    public static OptimizedCapabilitySnapshot QueryCapabilities(ExecutionConfiguration executionConfiguration)
    {
        return OptimizedCapabilities.QueryCapabilities(
            OptimizedExecutionConfigurationMapper.FromProtocol(executionConfiguration)
        );
    }

    /// <summary>Creates graph-only execution from a complete, canonical-name fp32 parameter registry.</summary>
    /// <param name="modelConfiguration">Validated model shape and loss.</param>
    /// <param name="executionConfiguration">Exact registered route matching TStorage.</param>
    /// <param name="parameters">
    /// Complete primary tensors; existing registry admission captures independent storage.
    /// </param>
    public static OptimizedExecution<TStorage> CreateGraph<TStorage>(
        ModelConfiguration modelConfiguration,
        ExecutionConfiguration executionConfiguration,
        IReadOnlyDictionary<string, FloatTensor<float>> parameters
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ConfigurationRecord configuration = CaptureConfiguration<TStorage>(
            modelConfiguration,
            executionConfiguration,
            null
        );
        return new OptimizedExecution<TStorage>(
            configuration,
            CaptureParameters(configuration, parameters),
            null,
            null,
            null
        );
    }

    private static ConfigurationRecord CaptureConfiguration<TStorage>(
        ModelConfiguration modelConfiguration,
        ExecutionConfiguration executionConfiguration,
        OptimizerConfiguration? optimizerConfiguration
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ConfigurationRecord configuration = ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                ConfigurationRecord.ContractId,
                modelConfiguration,
                null,
                optimizerConfiguration,
                executionConfiguration
            )
        );
        // The existing route guard rejects CLR dtype mismatch and unavailable SIMD before allocating parameters.
        _ = new OptimizedKernelSet<TStorage>(configuration);
        return configuration;
    }

    private static OptimizedParameterRegistry CaptureParameters(
        ConfigurationRecord configuration,
        IReadOnlyDictionary<string, FloatTensor<float>> parameters
    )
    {
        ArgumentNullException.ThrowIfNull(parameters);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        // Capture actual supplied names; a caller's comparer must not admit noncanonical aliases.
        Dictionary<string, FloatTensor> captured = new(parameters, StringComparer.Ordinal);
        if (captured.Count != plan.Count)
        {
            throw new ArgumentException(
                "Native parameters must cover the complete canonical registry.",
                nameof(parameters)
            );
        }

        List<OptimizedParameterCandidate> candidates = [with(plan.Count)];
        foreach (ParameterShapeDescriptor descriptor in plan)
        {
            if (!captured.TryGetValue(descriptor.Name.CanonicalName, out FloatTensor? tensor))
            {
                throw new ArgumentException(
                    $"Native parameters omitted {descriptor.Name.CanonicalName}.",
                    nameof(parameters)
                );
            }

            candidates.Add(new OptimizedParameterCandidate(descriptor.Name, TensorViewBinding.Create(tensor)));
        }

        return OptimizedParameterRegistry.Create(configuration, candidates);
    }
}
