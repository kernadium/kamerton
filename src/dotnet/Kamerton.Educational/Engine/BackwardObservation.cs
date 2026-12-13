using System;
using System.Collections.Generic;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;

namespace Kamerton.Educational.Engine;

/// <summary>Optional stored signals only; no observer can suppress the returned parameter gradients.</summary>
internal interface IBackwardObserver
{
    bool CapturePerSampleLosses { get; }
    void ArriveAtBlock(int blockNumber, ResidualStreamGradient arriving);
    void RecordGatedActivationGradient(int blockNumber, GatedActivationGradient gradient);
    void RecordNormalizationGradient(int blockNumber, TensorView gradient);
    void RecordFinalNormalizationGradient(TensorView gradient);
    EducationalDiagnosticRuntimeEvidence? Complete(
        ActivationCache cache,
        GradientRegistry registry,
        GraphLossBackwardResult loss
    );
}

/// <summary>The ordinary reverse pass retains no optional signals and allocates no recorder arrays.</summary>
internal sealed class NullBackwardObserver : IBackwardObserver
{
    private NullBackwardObserver() { }

    internal static NullBackwardObserver Instance { get; } = new();
    public bool CapturePerSampleLosses => false;

    public void ArriveAtBlock(int blockNumber, ResidualStreamGradient arriving) { }

    public void RecordGatedActivationGradient(int blockNumber, GatedActivationGradient gradient) { }

    public void RecordNormalizationGradient(int blockNumber, TensorView gradient) { }

    public void RecordFinalNormalizationGradient(TensorView gradient) { }

    public EducationalDiagnosticRuntimeEvidence? Complete(
        ActivationCache cache,
        GradientRegistry registry,
        GraphLossBackwardResult loss
    )
    {
        return null;
    }
}

/// <summary>One admitted diagnostic selection; stage callbacks never inspect exported flags.</summary>
internal sealed class DiagnosticBackwardObserver : IBackwardObserver
{
    private readonly TensorSequenceObserver gatedActivationGradients;
    private readonly TensorSequenceObserver layerActivationGradients;
    private readonly TensorSequenceObserver normalizationOutputGradients;
    private readonly TensorSequenceObserver alignedLayerActivationGradients;
    private readonly bool captureOutputGradient;
    private readonly int finalLayer;

    private DiagnosticBackwardObserver(GraphDiagnosticCapture selection, int blockCount)
    {
        bool nativeInspection = selection.HasFlag(GraphDiagnosticCapture.NativeInspection);
        finalLayer = blockCount;
        gatedActivationGradients = TensorSequenceObserver.For(
            nativeInspection || selection.HasFlag(GraphDiagnosticCapture.GatedActivationGradients),
            blockCount
        );
        layerActivationGradients = TensorSequenceObserver.For(nativeInspection, blockCount + 1);
        normalizationOutputGradients = TensorSequenceObserver.For(nativeInspection, blockCount + 1);
        alignedLayerActivationGradients = TensorSequenceObserver.For(
            selection.HasFlag(GraphDiagnosticCapture.LayerActivationGradients),
            blockCount + 1
        );
        CapturePerSampleLosses = selection.HasFlag(GraphDiagnosticCapture.PerSampleLosses);
        captureOutputGradient = selection.HasFlag(GraphDiagnosticCapture.OutputGradient);
    }

    internal static IBackwardObserver For(GraphDiagnosticCapture selection, int blockCount)
    {
        return selection == GraphDiagnosticCapture.None
            ? NullBackwardObserver.Instance
            : new DiagnosticBackwardObserver(selection, blockCount);
    }

    public bool CapturePerSampleLosses { get; }

    public void ArriveAtBlock(int blockNumber, ResidualStreamGradient arriving)
    {
        layerActivationGradients.Observe(blockNumber, arriving.Values);
        alignedLayerActivationGradients.Observe(blockNumber, arriving.Values);
    }

    public void RecordGatedActivationGradient(int blockNumber, GatedActivationGradient gradient)
    {
        gatedActivationGradients.Observe(blockNumber, gradient.Values);
    }

    public void RecordNormalizationGradient(int blockNumber, TensorView gradient)
    {
        normalizationOutputGradients.Observe(blockNumber, gradient);
    }

    public void RecordFinalNormalizationGradient(TensorView gradient)
    {
        normalizationOutputGradients.Observe(finalLayer, gradient);
        alignedLayerActivationGradients.Observe(finalLayer, gradient);
    }

    public EducationalDiagnosticRuntimeEvidence Complete(
        ActivationCache cache,
        GradientRegistry registry,
        GraphLossBackwardResult loss
    )
    {
        // Native inspection's final composite is [B,O]; the aligned normalization operand is [B,D].
        layerActivationGradients.Observe(finalLayer, loss.OutputGradient);
        return new EducationalDiagnosticRuntimeEvidence(
            cache.BatchIdentity,
            cache,
            gatedActivationGradients.Values,
            layerActivationGradients.Values,
            registry,
            loss.PerSampleLosses,
            normalizationOutputGradients.Values,
            alignedLayerActivationGradients.Values,
            captureOutputGradient ? loss.OutputGradient : null
        );
    }
}

/// <summary>A selected sequence retains fresh tensor references; an unselected sequence does nothing.</summary>
internal closed class TensorSequenceObserver
{
    internal abstract IReadOnlyList<TensorView>? Values { get; }

    internal abstract void Observe(int index, TensorView tensor);

    internal static TensorSequenceObserver For(bool selected, int count)
    {
        return selected ? new Retained(count) : Ignored.Instance;
    }

    private sealed class Ignored : TensorSequenceObserver
    {
        internal static Ignored Instance { get; } = new();
        internal override IReadOnlyList<TensorView>? Values => null;

        internal override void Observe(int index, TensorView tensor) { }
    }

    private sealed class Retained(int count) : TensorSequenceObserver
    {
        private readonly TensorView[] values = new TensorView[count];
        internal override IReadOnlyList<TensorView> Values => Array.AsReadOnly(values);

        internal override void Observe(int index, TensorView tensor)
        {
            values[index] = tensor;
        }
    }
}
