using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels.RmsNorm;

namespace Kamerton.Educational.Engine;

/// <summary>Normalizes each example; the kernels retain the exact feature and example reduction orders.</summary>
internal sealed class RmsNormLayer(string name, ParameterName scaleName, double epsilon) : Layer(name, scaleName)
{
    private readonly double epsilon = epsilon;
    internal ParameterName ScaleName { get; } = scaleName;

    internal NormalizationStage Normalize(ResidualStream stream, ForwardPass pass)
    {
        TensorView scale = pass.Parameters.GetTensor(ScaleName);
        RmsNormForwardResult normalized = RmsNormForward.Execute(stream.Values, scale, epsilon, pass.Execution);
        return new NormalizationStage(
            new NormalizationRecord(stream.Values, scale, normalized.InverseRootMeanSquare),
            new NormalizedStream(normalized.Normalized, normalized.MeanSquare, normalized.InverseRootMeanSquare)
        );
    }

    internal TensorView Backward(NormalizationRecord record, TensorView arriving, BackwardPass pass)
    {
        RmsNormBackwardResult result = RmsNormBackward.Execute(
            record.ResidualStream,
            record.NormalizationScale,
            arriving,
            record.InverseRootMeanSquare,
            pass.Execution
        );
        pass.Add(ScaleName, result.NormalizationScaleGradient);
        return result.InputGradient;
    }
}

/// <summary>The stored inputs and statistic needed to differentiate one normalization.</summary>
internal readonly record struct NormalizationRecord(
    TensorView ResidualStream,
    TensorView NormalizationScale,
    TensorView InverseRootMeanSquare
);

/// <summary>The actual operands and stored result of one normalization; no observer repeats a lookup.</summary>
internal readonly record struct NormalizationStage(NormalizationRecord Inputs, NormalizedStream Output);
