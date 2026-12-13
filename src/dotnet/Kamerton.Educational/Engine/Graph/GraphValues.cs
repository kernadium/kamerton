using System.Diagnostics;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Engine.Graph;

// These names describe stored boundaries, not extra buffers or new numerical operations.
[DebuggerDisplay("{Display,nq}")]
internal readonly record struct ResidualStream(TensorView Values)
{
    private string Display => TensorText.Describe("residual stream", Values);
}

[DebuggerDisplay("{Display,nq}")]
internal readonly record struct NormalizedStream(
    TensorView Values,
    TensorView MeanSquare,
    TensorView InverseRootMeanSquare
)
{
    private string Display => TensorText.Describe("normalized stream", Values);
}

[DebuggerTypeProxy(typeof(NeuronSignalsDebugView))]
internal readonly record struct NeuronSignals(TensorView UpProjection, TensorView GateProjection);

[DebuggerDisplay("{Display,nq}")]
internal readonly record struct GatedActivation(TensorView Values)
{
    private string Display => TensorText.Describe("gated activation", Values);
}

[DebuggerDisplay("{Display,nq}")]
internal readonly record struct BlockDelta(TensorView Values)
{
    private string Display => TensorText.Describe("block delta", Values);
}

[DebuggerDisplay("{Display,nq}")]
internal readonly record struct Predictions(TensorView Values)
{
    private string Display => TensorText.Describe("predictions", Values);
}

[DebuggerDisplay("{Display,nq}")]
internal readonly record struct ResidualStreamGradient(TensorView Values)
{
    private string Display => TensorText.Describe("residual stream gradient", Values);
}

[DebuggerDisplay("{Display,nq}")]
internal readonly record struct GatedActivationGradient(TensorView Values)
{
    private string Display => TensorText.Describe("gated activation gradient", Values);
}

[DebuggerDisplay("{Display,nq}")]
internal readonly record struct NeuronSignalGradients(TensorView UpProjectionGradient, TensorView GateGradient)
{
    private string Display =>
        TensorText.Describe("up projection gradient", UpProjectionGradient)
        + "; "
        + TensorText.Describe("gate gradient", GateGradient);
}
