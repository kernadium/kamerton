using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Parameter;

namespace Kamerton.Educational.Engine.Graph;

/// <summary>One complete loss evaluation and its parameter and input gradients.</summary>
internal sealed record GraphBackwardResult(
    TensorView Loss,
    TensorView InputGradient,
    GradientRegistry GradientRegistry,
    EducationalDiagnosticRuntimeEvidence? DiagnosticEvidence = null
);

/// <summary>Optional engine-owned tensors retained from one ordinary backward execution.</summary>
/// <remarks>
/// Production captures use read-only lists and retain existing immutable graph tensors, not optimizer state.
/// The final composite layer uses the loss/output gradient, not the final-normalized input gradient.
/// NormalizationOutputGradients uses block order [0, block_count), followed by final RMSNorm at block_count.
/// These are the actual [B,D] derivatives entering RMSNorm backward: normalizedGradient for each block,
/// and outputInputGradient for final RMSNorm, distinct from LayerActivationGradients' final [B,O] loss gradient.
/// Selected export uses AlignedLayerActivationGradients for all [B,D] layers and a separate OutputGradient [B,O].
/// Neither export group changes the inherited native LayerActivationGradients final metric.
/// Per-sample losses are retained only when explicitly selected by the admitted loss route.
/// </remarks>
internal sealed record EducationalDiagnosticRuntimeEvidence(
    BatchIdentity BatchIdentity,
    ActivationCache? ActivationCache,
    IReadOnlyList<TensorView>? GatedActivationGradients,
    IReadOnlyList<TensorView>? LayerActivationGradients,
    GradientRegistry? ParameterGradients,
    TensorView? PerSampleLosses,
    IReadOnlyList<TensorView>? NormalizationOutputGradients,
    IReadOnlyList<TensorView>? AlignedLayerActivationGradients = null,
    TensorView? OutputGradient = null
);

/// <summary>GRAPH-001 reverse orchestration over one matching forward cache.</summary>
internal static class GraphBackward
{
    internal static GraphBackwardResult Execute(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        ParameterRegistry masterParameters,
        ComputeParameterRegistry computeParameters,
        ActivationCache activationCache,
        TensorView target,
        string batchIdentity,
        ValidatedExecutionConfiguration executionConfiguration,
        GraphDiagnosticCapture capture = GraphDiagnosticCapture.None
    )
    {
        AdmitAndConsume(
            configuration,
            workload,
            masterParameters,
            computeParameters,
            activationCache,
            target,
            batchIdentity,
            executionConfiguration,
            capture
        );
        IBackwardObserver observer = DiagnosticBackwardObserver.For(capture, configuration.BlockCount);
        BackwardPass pass = new(computeParameters, executionConfiguration, observer);
        ModelBackwardResult result = computeParameters.Model.Backward(
            activationCache,
            target,
            Loss.From(workload),
            pass
        );
        GradientRegistry registry = pass.Complete(masterParameters);
        return new GraphBackwardResult(
            result.Loss.Loss,
            result.InputGradient,
            registry,
            observer.Complete(activationCache, registry, result.Loss)
        );
    }

    /// <summary>
    /// Preserves admission/refusal order and consumes the one-use cache before either arithmetic traversal.
    /// </summary>
    internal static void AdmitAndConsume(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        ParameterRegistry masterParameters,
        ComputeParameterRegistry computeParameters,
        ActivationCache activationCache,
        TensorView target,
        string batchIdentity,
        ValidatedExecutionConfiguration executionConfiguration,
        GraphDiagnosticCapture capture
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(workload);
        ArgumentNullException.ThrowIfNull(masterParameters);
        ArgumentNullException.ThrowIfNull(computeParameters);
        ArgumentNullException.ThrowIfNull(activationCache);
        ArgumentNullException.ThrowIfNull(target);
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireImplementedCapture(capture);
        computeParameters.RequireBinding(configuration, masterParameters, executionConfiguration);
        activationCache.RequireStructure(configuration, workload);
        Loss.RequireTarget(configuration, workload, target);
        activationCache.Consume(
            computeParameters.ParameterGenerationId,
            BatchIdentity.Parse(batchIdentity),
            executionConfiguration.Profile
        );
    }

    private static void RequireImplementedCapture(GraphDiagnosticCapture capture)
    {
        const GraphDiagnosticCapture Supported =
            GraphDiagnosticCapture.GatedActivationGradients
            | GraphDiagnosticCapture.LayerActivationGradients
            | GraphDiagnosticCapture.OutputGradient
            | GraphDiagnosticCapture.NativeInspection
            | GraphDiagnosticCapture.PerSampleLosses;
        if ((capture & ~Supported) != GraphDiagnosticCapture.None)
        {
            throw new ArgumentException("The requested native diagnostic capture is not implemented.");
        }
    }
}
