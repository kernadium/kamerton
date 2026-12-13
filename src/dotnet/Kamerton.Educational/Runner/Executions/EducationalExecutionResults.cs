using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;

namespace Kamerton.Educational.Runner.Executions;

/// <summary>Immutable prediction, optional scalar loss and optional retained activation cache.</summary>
public sealed class EducationalExecutionForwardResult
{
    internal EducationalExecutionForwardResult(
        object owner,
        TensorView output,
        ActivationCache? activationCache,
        float? loss,
        JsonElement? inputIdentity = null
    )
    {
        Owner = owner;
        Output = output;
        ActivationCache = activationCache;
        Loss = loss;
        InputIdentity = inputIdentity;
    }

    internal object Owner { get; }
    internal ActivationCache? ActivationCache { get; }
    internal JsonElement? InputIdentity { get; }

    /// <summary>Gets the original compute-dtype prediction tensor, usable after cache consumption.</summary>
    public TensorView Output { get; }

    /// <summary>Gets the FP32 scalar loss, or null when no loss was requested.</summary>
    public float? Loss { get; }

    /// <summary>
    /// Gets whether forward retained a cache; this does not assert it is still live or usable by Backward.
    /// </summary>
    public bool HasActivationCache => ActivationCache is not null;
}

/// <summary>Immutable loss and gradients from the existing educational backward pass.</summary>
public sealed class EducationalExecutionBackwardResult
{
    internal EducationalExecutionBackwardResult(
        GraphBackwardResult result,
        ParameterRegistry? sourceParameters = null,
        OptimizerPhaseIdentity? phaseIdentity = null,
        EducationalExecutionForwardResult? sourceForward = null
    )
    {
        SourceParameters = sourceParameters;
        PhaseIdentity = phaseIdentity;
        SourceForward = sourceForward;
        GradientRegistry = result.GradientRegistry;
        DiagnosticEvidence = result.DiagnosticEvidence;
        Loss = result.Loss.GetReadOnlyStorage<float>()[0];
        InputGradient = result.InputGradient;
        Dictionary<string, TensorView> gradients = [with(System.StringComparer.Ordinal)];
        foreach (GradientRegistryEntry entry in result.GradientRegistry)
        {
            gradients.Add(entry.Name.CanonicalName, entry.Tensor);
        }

        Gradients = new ReadOnlyDictionary<string, TensorView>(gradients);
    }

    internal ParameterRegistry? SourceParameters { get; }
    internal OptimizerPhaseIdentity? PhaseIdentity { get; }

    // Inspection must pair stored signals and derivatives from the same pass, not merely the same generation.
    internal EducationalExecutionForwardResult? SourceForward { get; }
    internal GradientRegistry GradientRegistry { get; }
    internal EducationalDiagnosticRuntimeEvidence? DiagnosticEvidence { get; }

    /// <summary>Gets the FP32 scalar loss.</summary>
    public float Loss { get; }

    /// <summary>Gets the original compute-dtype input gradient.</summary>
    public TensorView InputGradient { get; }

    /// <summary>Gets the canonical FP32 parameter gradients without copying tensor values.</summary>
    public IReadOnlyDictionary<string, TensorView> Gradients { get; }
}

/// <summary>Immutable primary parameters and diagnostic update count; not a restart checkpoint.</summary>
public sealed class EducationalExecutionSnapshot
{
    internal EducationalExecutionSnapshot(
        ParameterRegistry parameters,
        ulong? updateCount,
        string? sourceStateConfigurationSha256
    )
    {
        ParameterGenerationId = parameters.ParameterGenerationId;
        UpdateCount = updateCount;
        SourceStateConfigurationSha256 = sourceStateConfigurationSha256;
        Registry = parameters;
        Dictionary<string, TensorView> captured = [with(System.StringComparer.Ordinal)];
        foreach (ParameterRegistryEntry entry in parameters)
        {
            captured.Add(entry.Name.CanonicalName, entry.Tensor);
        }

        Parameters = new ReadOnlyDictionary<string, TensorView>(captured);
    }

    /// <summary>
    /// Gets the retained parameter transaction generation, distinct from the parameter-content fingerprint.
    /// </summary>
    public ParameterGenerationId ParameterGenerationId { get; }

    /// <summary>Gets the completed update count, or null when execution has no optimizer.</summary>
    public ulong? UpdateCount { get; }

    /// <summary>
    /// Gets the authenticated producing configuration of the state consumed by this operation, or null for a graph.
    /// </summary>
    public string? SourceStateConfigurationSha256 { get; }

    /// <summary>Gets original FP32 primary tensors, retained independently of later generations.</summary>
    public IReadOnlyDictionary<string, TensorView> Parameters { get; }

    internal ParameterRegistry Registry { get; }
}

/// <summary>One completed atomic training step, with pre-update prediction/gradients and post-update state.</summary>
public sealed class EducationalExecutionStepResult
{
    internal EducationalExecutionStepResult(
        TensorView output,
        GraphBackwardResult backward,
        EducationalTrainingSnapshot snapshot,
        string sourceStateConfigurationSha256
    )
    {
        Output = output;
        Backward = new EducationalExecutionBackwardResult(backward);
        Snapshot = new EducationalExecutionSnapshot(
            snapshot.Parameters,
            snapshot.OptimizerState.CohortAges.UpdateCount,
            sourceStateConfigurationSha256
        );
    }

    /// <summary>Gets the original compute-dtype prediction before the update.</summary>
    public TensorView Output { get; }

    /// <summary>Gets the loss and gradients actually used by this step.</summary>
    public EducationalExecutionBackwardResult Backward { get; }

    /// <summary>Gets immutable parameters and count from the adopted generation.</summary>
    public EducationalExecutionSnapshot Snapshot { get; }

    /// <summary>Gets the authenticated source-state producer before this step changed the state.</summary>
    public string SourceStateConfigurationSha256 => Snapshot.SourceStateConfigurationSha256!;
}
