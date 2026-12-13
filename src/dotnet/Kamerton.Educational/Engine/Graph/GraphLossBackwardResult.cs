using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Engine.Graph;

/// <summary>One graph loss and the matching output gradient.</summary>
internal sealed record GraphLossBackwardResult(
    TensorView Loss,
    TensorView OutputGradient,
    TensorView? PerSampleLosses = null
);
