using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Training;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Runner.Executions;

/// <summary>Immutable typed prediction, optional scalar loss and optional retained activation cache.</summary>
public sealed class OptimizedExecutionForwardResult<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal OptimizedExecutionForwardResult(
        FloatTensor<TStorage> output,
        OptimizedActivationCache<TStorage>? activationCache,
        ParameterGenerationId parameterGenerationId,
        BatchIdentity batchIdentity,
        float? loss
    )
    {
        Output = output;
        ActivationCache = activationCache;
        ParameterGenerationId = parameterGenerationId;
        BatchIdentity = batchIdentity;
        Loss = loss;
    }

    internal OptimizedActivationCache<TStorage>? ActivationCache { get; }

    /// <summary>Gets the immutable output in its actual compute storage dtype, without copying.</summary>
    public FloatTensor<TStorage> Output { get; }

    /// <summary>Gets the FP32 scalar loss, or null when no loss was requested.</summary>
    public float? Loss { get; }

    /// <summary>
    /// Gets whether forward retained a cache; this does not assert it is still live or usable by Backward.
    /// </summary>
    public bool HasActivationCache => ActivationCache is not null;

    /// <summary>Gets the exact source parameter generation.</summary>
    public ParameterGenerationId ParameterGenerationId { get; }

    /// <summary>Gets the batch identity bound to the retained forward cache.</summary>
    public BatchIdentity BatchIdentity { get; }
}

/// <summary>Loss and complete gradients from one successful backward operation.</summary>
public sealed class OptimizedExecutionBackwardResult<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal OptimizedExecutionBackwardResult(
        OptimizedGraphBackwardResult<TStorage> result,
        OptimizedParameterRegistry? sourceParameters = null,
        OptimizedActivationCache<TStorage>? sourceActivationCache = null
    )
    {
        SourceParameters = sourceParameters;
        SourceCacheAuthority = sourceActivationCache?.InspectionIdentity;
        BatchIdentity = result.Receipt.Scope.BatchIdentity;
        GradientRegistry = result.Gradients;
        Loss = result.Loss.Values[0];
        InputGradient = result.InputGradient;
        ParameterGenerationId = result.Gradients.SourceParameterGenerationId;
        Dictionary<string, FloatTensor> gradients = [with(System.StringComparer.Ordinal)];
        foreach (OptimizedGradientEntry entry in result.Gradients)
        {
            gradients.Add(entry.Name.CanonicalName, entry.Tensor);
        }

        Gradients = new ReadOnlyDictionary<string, FloatTensor>(gradients);
    }

    internal OptimizedParameterRegistry? SourceParameters { get; }
    internal object? SourceCacheAuthority { get; }
    internal BatchIdentity BatchIdentity { get; }
    internal OptimizedGradientRegistry GradientRegistry { get; }

    /// <summary>Gets the fp32 scalar loss.</summary>
    public float Loss { get; }

    /// <summary>Gets the immutable input gradient in the compute storage dtype.</summary>
    public FloatTensor<TStorage> InputGradient { get; }

    /// <summary>Gets every fp32 parameter gradient by canonical name, without copying tensor values.</summary>
    public IReadOnlyDictionary<string, FloatTensor<float>> Gradients { get; }

    /// <summary>Gets the source generation shared by all gradients.</summary>
    public ParameterGenerationId ParameterGenerationId { get; }
}

/// <summary>Complete numerical results and the jointly adopted post-update parameter snapshot.</summary>
public sealed class OptimizedExecutionStepResult<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal OptimizedExecutionStepResult(OptimizedTrainingStepResult<TStorage> result)
    {
        Output = result.Forward.Output;
        Backward = new OptimizedExecutionBackwardResult<TStorage>(result.Backward);
        Snapshot = new OptimizedExecutionSnapshot(
            result.Snapshot.Parameters,
            result.Snapshot.OptimizerState.CohortAges.UpdateCount,
            result.SourceStateConfigurationSha256
        );
    }

    /// <summary>Gets the pre-update output in its actual compute storage dtype.</summary>
    public FloatTensor<TStorage> Output { get; }

    /// <summary>Gets loss and gradients computed from the pre-update generation.</summary>
    public OptimizedExecutionBackwardResult<TStorage> Backward { get; }

    /// <summary>Gets the immutable post-update parameter snapshot.</summary>
    public OptimizedExecutionSnapshot Snapshot { get; }

    /// <summary>Gets the authenticated source-state producer before this step changed the state.</summary>
    public string SourceStateConfigurationSha256 => Snapshot.SourceStateConfigurationSha256!;
}
