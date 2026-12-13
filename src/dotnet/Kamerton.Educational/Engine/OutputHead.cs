using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels.Dense;
using Kamerton.Educational.Kernels.Matrix;

namespace Kamerton.Educational.Engine;

/// <summary>A linear or affine output head, selected once from the admitted model.</summary>
internal closed class OutputHead : Layer
{
    private static readonly ParameterName WeightName = new("output_projection.weight");
    private static readonly ParameterName BiasName = new("output_projection.bias");

    private OutputHead(params ParameterName[] names)
        : base("output_projection", names) { }

    internal static OutputHead Create(bool outputBias)
    {
        return outputBias ? new Affine() : new Linear();
    }

    internal Predictions Predict(NormalizedStream normalized, ForwardPass pass)
    {
        TensorView output = Project(normalized.Values, pass);
        RecordProjection();
        return new Predictions(output);
    }

    private protected abstract TensorView Project(TensorView normalized, ForwardPass pass);

    internal abstract TensorView Backward(TensorView normalized, TensorView arriving, BackwardPass pass);

    private sealed class Linear() : OutputHead(WeightName)
    {
        private protected override TensorView Project(TensorView normalized, ForwardPass pass)
        {
            return MatrixMultiplication
                .Execute(normalized, pass.Parameters.GetTensor(WeightName).TransposeRankTwo(), pass.Execution)
                .Result;
        }

        internal override TensorView Backward(TensorView normalized, TensorView arriving, BackwardPass pass)
        {
            MatrixBackwardResult result = MatrixBackward.Execute(
                normalized,
                pass.Parameters.GetTensor(WeightName),
                arriving,
                pass.Execution
            );
            pass.Add(WeightName, result.WeightGradient);
            return result.InputGradient;
        }
    }

    private sealed class Affine() : OutputHead(WeightName, BiasName)
    {
        private protected override TensorView Project(TensorView normalized, ForwardPass pass)
        {
            return DenseForward
                .Execute(
                    normalized,
                    pass.Parameters.GetTensor(WeightName),
                    pass.Parameters.GetTensor(BiasName),
                    pass.Execution
                )
                .Result;
        }

        internal override TensorView Backward(TensorView normalized, TensorView arriving, BackwardPass pass)
        {
            DenseBackwardResult result = DenseBackward.Execute(
                normalized,
                pass.Parameters.GetTensor(WeightName),
                arriving,
                pass.Execution
            );
            pass.Add(WeightName, result.WeightGradient);
            pass.Add(BiasName, result.BiasGradient);
            return result.InputGradient;
        }
    }
}
