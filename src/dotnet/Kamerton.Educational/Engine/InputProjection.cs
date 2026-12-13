using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels.Matrix;

namespace Kamerton.Educational.Engine;

/// <summary>Projects source features into the residual stream, without a bias or intermediate copy.</summary>
internal sealed class InputProjection : Layer
{
    private static readonly ParameterName InputWeightName = new("input_projection.weight");

    internal InputProjection()
        : base("input_projection", InputWeightName) { }

    internal ParameterName WeightName { get; } = InputWeightName;

    internal ResidualStream Project(TensorView computeInput, ForwardPass pass)
    {
        TensorView weight = pass.Parameters.GetTensor(WeightName);
        TensorView output = MatrixMultiplication
            .Execute(computeInput, weight.TransposeRankTwo(), pass.Execution)
            .Result;
        RecordProjection();
        return new ResidualStream(output);
    }

    internal TensorView Backward(TensorView computeInput, ResidualStreamGradient arriving, BackwardPass pass)
    {
        MatrixBackwardResult result = MatrixBackward.Execute(
            computeInput,
            pass.Parameters.GetTensor(WeightName),
            arriving.Values,
            pass.Execution
        );
        pass.Add(WeightName, result.WeightGradient);
        return result.InputGradient;
    }
}
