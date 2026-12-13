using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Neurons;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.Residual;

namespace Kamerton.Educational.Engine;

/// <summary>Normalize, run the neurons, collect their delta, then add that delta to the stream once.</summary>
internal sealed class ResidualBlock : Layer
{
    internal ResidualBlock(
        ModelConfiguration configuration,
        int blockNumber,
        BlockParameterNames names,
        EducationalExecutionProfile profile
    )
        : base(names.Name, names.Normalization, names.UpProjection, names.GateProjection, names.DownProjection)
    {
        BlockNumber = blockNumber;
        Normalization = new RmsNormLayer(names.Name + ".normalization", names.Normalization, configuration.RmsEpsilon);
        SwiGlu = SwiGluLayer.Create(configuration, blockNumber, names, profile);
        DownProjection = new DownProjection(names.Name + ".down_projection", names.DownProjection);
    }

    internal int BlockNumber { get; }
    internal RmsNormLayer Normalization { get; }
    internal SwiGluLayer SwiGlu { get; }
    internal DownProjection DownProjection { get; }

    internal ResidualStream Forward(ResidualStream stream, ForwardPass pass)
    {
        NormalizationStage normalization = Normalization.Normalize(stream, pass);
        NormalizedStream normalized = normalization.Output;
        // Bind this pass's immutable generation once; stable neuron objects never retain or re-point weights.
        NeuronWeightsBinding weights = SwiGlu.Bind(pass.Parameters, DownProjection);
        NeuronSignals signals = SwiGlu.Project(normalized, weights);
        GatedActivation activation = SwiGlu.Activate(signals);
        BlockDelta delta = DownProjection.Collect(activation, pass);
        ResidualStream next = new(ResidualForward.Execute(stream.Values, delta.Values, pass.Execution));
        pass.Observer.ObserveBlock(
            BlockNumber,
            new BlockForwardValues(normalization.Inputs, normalized, signals, activation, next)
        );

        return next;
    }

    internal ResidualStreamGradient Backward(
        BlockActivationRecord record,
        ResidualStreamGradient arriving,
        BackwardPass pass
    )
    {
        // GRAPH-001 backward stage order is part of the numerical and first-refusal contract.
        // 1. The residual add sends the arriving gradient into both branches.
        ResidualBackwardResult residual = ResidualBackward.Execute(arriving.Values, pass.Execution);

        // 2. Collective down projection, followed by 3. each neuron's compound SwiGLU split.
        MatrixBackwardResult down = DownProjection.Backward(
            record.GatedActivation,
            residual.DownProjectionGradient,
            pass
        );
        GatedActivationGradient activationGradient = new(down.InputGradient);
        NeuronSignalGradients split = SwiGlu.Gradients(
            new NeuronSignals(record.UpProjection, record.GateProjection),
            activationGradient
        );

        // 4 and 5. The kernels reduce up, then gate gradients in their original order.
        MatrixBackwardResult up = MatrixBackward.Execute(
            record.Normalized,
            pass.Parameters.GetTensor(SwiGlu.UpProjectionName),
            split.UpProjectionGradient,
            pass.Execution
        );
        MatrixBackwardResult gate = MatrixBackward.Execute(
            record.Normalized,
            pass.Parameters.GetTensor(SwiGlu.GateProjectionName),
            split.GateGradient,
            pass.Execution
        );

        // 6. Add up before gate, storing once; 7. differentiate the cached normalization.
        TensorView normalizedGradient = ResidualForward.Execute(up.InputGradient, gate.InputGradient, pass.Execution);
        pass.Observer.RecordNormalizationGradient(BlockNumber, normalizedGradient);
        TensorView throughNormalization = Normalization.Backward(
            new NormalizationRecord(record.ResidualStream, record.NormalizationScale, record.InverseRootMeanSquare),
            normalizedGradient,
            pass
        );
        pass.Add(SwiGlu.UpProjectionName, up.WeightGradient);
        pass.Add(SwiGlu.GateProjectionName, gate.WeightGradient);
        pass.Add(DownProjection.WeightName, down.WeightGradient);

        // 8. Fixed-order residual-branch combination, after the normalization gradient store.
        ResidualStreamGradient result = new(
            ResidualForward.Execute(residual.ResidualStreamGradient, throughNormalization, pass.Execution)
        );
        pass.Observer.RecordGatedActivationGradient(BlockNumber, activationGradient);
        return result;
    }
}
