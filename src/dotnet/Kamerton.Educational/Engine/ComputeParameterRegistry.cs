using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;

namespace Kamerton.Educational.Engine;

/// <summary>One named parameter view resolved for the selected compute-storage profile.</summary>
internal sealed record ComputeParameterEntry(ParameterName Name, TensorView Tensor);

/// <summary>
/// Parameter-generation-bound compute views. The fp32 profile borrows immutable master views;
/// mixed precision owns one persistent rounded copy instead of recopying all parameters per batch.
/// </summary>
internal sealed class ComputeParameterRegistry
{
    private readonly ParameterRegistry activationCacheOwner;
    private readonly ModelConfiguration configuration;
    private readonly Dictionary<string, ComputeParameterEntry> entriesByName;

    private ComputeParameterRegistry(
        Dictionary<string, ComputeParameterEntry> entriesByName,
        ParameterGenerationId parameterGenerationId,
        EducationalExecutionProfile profile,
        ModelConfiguration configuration,
        ParameterRegistry activationCacheOwner,
        Model model
    )
    {
        this.entriesByName = entriesByName;
        this.configuration = configuration;
        this.activationCacheOwner = activationCacheOwner;
        ParameterGenerationId = parameterGenerationId;
        Profile = profile;
        Model = model;
    }

    internal ParameterGenerationId ParameterGenerationId { get; }

    internal EducationalExecutionProfile Profile { get; }

    internal Model Model { get; }

    internal static ComputeParameterRegistry Create(
        ModelConfiguration configuration,
        ParameterRegistry masterParameters,
        ValidatedExecutionConfiguration executionConfiguration,
        Model model
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(masterParameters);
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        ArgumentNullException.ThrowIfNull(model);
        if (model.Configuration != configuration || model.Profile != executionConfiguration.Profile)
        {
            throw new ParameterRegistryException("Model structure does not match the graph configuration.");
        }

        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
        if (masterParameters.Count != plan.Count)
        {
            throw new ParameterRegistryException("Master parameter count does not match the graph configuration.");
        }

        Dictionary<string, ComputeParameterEntry> entries = new(masterParameters.Count, StringComparer.Ordinal);
        for (int index = 0; index < masterParameters.Count; index++)
        {
            ParameterRegistryEntry master = masterParameters[index];
            ParameterShapeDescriptor expected = plan[index];
            RequireExpectedMaster(expected, master);
            TensorView computeTensor =
                executionConfiguration.Profile == EducationalExecutionProfile.Fp32Diagnostic
                    ? master.Tensor
                    : DTypeConversion.Execute(master.Tensor, executionConfiguration);
            entries.Add(master.Name.CanonicalName, new ComputeParameterEntry(master.Name, computeTensor));
        }

        return new ComputeParameterRegistry(
            entries,
            masterParameters.ParameterGenerationId,
            executionConfiguration.Profile,
            configuration,
            masterParameters,
            model
        );
    }

    internal TensorView GetTensor(ParameterName name)
    {
        ArgumentNullException.ThrowIfNull(name);
        return entriesByName.TryGetValue(name.CanonicalName, out ComputeParameterEntry? entry)
            ? entry.Tensor
            : throw new KeyNotFoundException($"Compute parameter registry does not contain {name.CanonicalName}.");
    }

    /// <summary>Publishes a graph cache only while its source parameter registry remains live.</summary>
    internal void RegisterActivationCache(ActivationCache cache)
    {
        activationCacheOwner.RegisterActivationCache(cache);
    }

    internal void RequireBinding(
        ModelConfiguration configuration,
        ParameterRegistry masterParameters,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(masterParameters);
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireGraphBinding(configuration, executionConfiguration);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
        if (
            !ParameterGenerationId.Equals(masterParameters.ParameterGenerationId)
            || masterParameters.Count != plan.Count
            || entriesByName.Count != plan.Count
        )
        {
            throw new ParameterRegistryException(
                "Compute parameters do not match the master generation or execution profile."
            );
        }

        ElementDType expectedComputeDType =
            Profile == EducationalExecutionProfile.Fp32Diagnostic ? ElementDType.Binary32 : ElementDType.BFloat16;
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor expected = plan[parameterIndex];
            ParameterRegistryEntry master = masterParameters[parameterIndex];
            RequireExpectedMaster(expected, master);
            if (
                !entriesByName.TryGetValue(expected.Name.CanonicalName, out ComputeParameterEntry? compute)
                || compute.Tensor.ElementDType != expectedComputeDType
                || !expected.Shape.Equals(compute.Tensor.Shape)
            )
            {
                throw new ParameterRegistryException(
                    "Compute parameter name, shape, or dtype does not match the graph configuration."
                );
            }
        }
    }

    internal void RequireGraphBinding(
        ModelConfiguration expectedConfiguration,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(expectedConfiguration);
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        if (Profile != executionConfiguration.Profile || configuration != expectedConfiguration)
        {
            throw new ParameterRegistryException(
                "Compute parameters do not match the graph configuration or execution profile."
            );
        }
    }

    private static void RequireExpectedMaster(ParameterShapeDescriptor expected, ParameterRegistryEntry master)
    {
        if (
            !string.Equals(expected.Name.CanonicalName, master.Name.CanonicalName, StringComparison.Ordinal)
            || !expected.Shape.Equals(master.Tensor.Shape)
        )
        {
            throw new ParameterRegistryException(
                "Master parameter name, order, or shape does not match the graph configuration."
            );
        }

        if (master.Tensor.ElementDType != ElementDType.Binary32)
        {
            throw new ParameterRegistryException("Master parameters must use fp32 storage.");
        }
    }
}
