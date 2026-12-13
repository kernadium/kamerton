using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels.Matrix;

namespace Kamerton.Educational.Engine;

/// <summary>Collects all neurons' contributions into one stored delta before the single residual addition.</summary>
internal sealed class DownProjection(string name, ParameterName weightName) : Layer(name, weightName)
{
    internal ParameterName WeightName { get; } = weightName;

    internal BlockDelta Collect(GatedActivation activation, ForwardPass pass)
    {
        TensorView weight = pass.Parameters.GetTensor(WeightName);
        TensorView output = MatrixMultiplication
            .Execute(activation.Values, weight.TransposeRankTwo(), pass.Execution)
            .Result;
        RecordProjection();
        return new BlockDelta(output);
    }

    internal MatrixBackwardResult Backward(TensorView activation, TensorView arriving, BackwardPass pass)
    {
        return MatrixBackward.Execute(activation, pass.Parameters.GetTensor(WeightName), arriving, pass.Execution);
    }
}
