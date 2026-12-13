using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;

namespace Kamerton.Educational.Engine;

/// <summary>Already-computed stage values, borrowed from one immutable forward generation.</summary>
/// <remarks>A value view avoids a heap record on prediction. Its default is not an admitted stage.</remarks>
internal readonly record struct BlockForwardValues(
    NormalizationRecord Normalization,
    NormalizedStream Normalized,
    NeuronSignals Signals,
    GatedActivation Activation,
    ResidualStream Next
);

/// <summary>An internal observation seam, not a public extension or arithmetic policy.</summary>
internal interface IForwardObserver
{
    void ObserveBlock(int blockNumber, in BlockForwardValues values);
    void ObserveCompleted(in ModelForwardValues values);
}

/// <summary>Prediction retains nothing and allocates no activation records.</summary>
internal sealed class NullForwardObserver : IForwardObserver
{
    private NullForwardObserver() { }

    internal static NullForwardObserver Instance { get; } = new();

    public void ObserveBlock(int blockNumber, in BlockForwardValues values) { }

    public void ObserveCompleted(in ModelForwardValues values) { }
}

/// <summary>Retains references to fresh kernel outputs for exactly one activation cache.</summary>
/// <remarks>The kernels never reuse handed-over storage; a read-only view alone would not guarantee that.</remarks>
internal sealed class ActivationRecorder : IForwardObserver
{
    private readonly ComputeParameterRegistry parameters;
    private readonly WorkloadConfiguration workload;
    private readonly ValidatedExecutionConfiguration execution;
    private readonly BatchIdentity batch;
    private readonly BlockActivationRecord[] blocks;
    private ActivationCache? completed;

    internal ActivationRecorder(
        ComputeParameterRegistry parameters,
        WorkloadConfiguration workload,
        ValidatedExecutionConfiguration execution,
        BatchIdentity batch
    )
    {
        this.parameters = parameters;
        this.workload = workload;
        this.execution = execution;
        this.batch = batch;
        blocks = new BlockActivationRecord[parameters.Model.Configuration.BlockCount];
    }

    public void ObserveBlock(int blockNumber, in BlockForwardValues values)
    {
        blocks[blockNumber] = new BlockActivationRecord(blockNumber, values);
    }

    public void ObserveCompleted(in ModelForwardValues values)
    {
        NormalizedStream final = values.FinalNormalization.Output;
        NormalizationRecord inputs = values.FinalNormalization.Inputs;
        completed = new ActivationCache(
            parameters.Model.Configuration,
            workload,
            execution.Profile,
            parameters.ParameterGenerationId,
            batch,
            values.ComputeInput,
            values.Predictions.Values,
            blocks,
            new FinalNormalizationActivationRecord(
                inputs.ResidualStream,
                inputs.NormalizationScale,
                final.MeanSquare,
                final.InverseRootMeanSquare,
                final.Values
            )
        );
    }

    /// <summary>Only the completed builder exposes a backward carrier; a recorder alone is not authority.</summary>
    internal ActivationCache Complete()
    {
        return completed
            ?? throw new InvalidOperationException("Activation recording has not completed its forward pass.");
    }
}
