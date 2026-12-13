using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>
/// The whole-layer reference's diagnostic capture: which arrays to fill and the evidence built from them.
/// </summary>
internal static class WholeLayerGraphDiagnostics
{
    /// <summary>
    /// The per-block arrays each requested diagnostic capture fills; null for captures not requested.
    /// </summary>
    internal static (
        TensorView[]? GatedActivationGradients,
        TensorView[]? LayerActivationGradients,
        TensorView[]? NormalizationOutputGradients,
        TensorView[]? AlignedLayerActivationGradients
    ) DiagnosticArrays(ModelConfiguration configuration, GraphDiagnosticCapture capture)
    {
        bool nativeInspection = capture.HasFlag(GraphDiagnosticCapture.NativeInspection);
        TensorView[]? gatedActivationGradients =
            nativeInspection || capture.HasFlag(GraphDiagnosticCapture.GatedActivationGradients)
                ? new TensorView[configuration.BlockCount]
                : null;
        TensorView[]? layerActivationGradients = nativeInspection ? new TensorView[configuration.BlockCount + 1] : null;
        TensorView[]? normalizationOutputGradients = nativeInspection
            ? new TensorView[configuration.BlockCount + 1]
            : null;
        TensorView[]? alignedLayerActivationGradients = capture.HasFlag(GraphDiagnosticCapture.LayerActivationGradients)
            ? new TensorView[configuration.BlockCount + 1]
            : null;
        return (
            gatedActivationGradients,
            layerActivationGradients,
            normalizationOutputGradients,
            alignedLayerActivationGradients
        );
    }

    internal static EducationalDiagnosticRuntimeEvidence? CaptureDiagnostics(
        ActivationCache cache,
        GradientRegistry gradients,
        GraphLossBackwardResult loss,
        GraphDiagnosticCapture capture,
        TensorView[]? gatedActivationGradients,
        TensorView[]? layerActivationGradients,
        TensorView[]? normalizationOutputGradients,
        TensorView[]? alignedLayerActivationGradients
    )
    {
        if (capture == GraphDiagnosticCapture.None)
        {
            return null;
        }

        // The final layer records the composite activation [B,D] and loss/output gradient [B,O].
        layerActivationGradients?[^1] = loss.OutputGradient;
        return new EducationalDiagnosticRuntimeEvidence(
            cache.BatchIdentity,
            cache,
            gatedActivationGradients is null ? null : Array.AsReadOnly(gatedActivationGradients),
            layerActivationGradients is null ? null : Array.AsReadOnly(layerActivationGradients),
            gradients,
            loss.PerSampleLosses,
            normalizationOutputGradients is null ? null : Array.AsReadOnly(normalizationOutputGradients),
            alignedLayerActivationGradients is null ? null : Array.AsReadOnly(alignedLayerActivationGradients),
            capture.HasFlag(GraphDiagnosticCapture.OutputGradient) ? loss.OutputGradient : null
        );
    }
}
