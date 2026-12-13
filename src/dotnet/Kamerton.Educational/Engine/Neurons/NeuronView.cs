using System;
using System.Diagnostics;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Parameter;

namespace Kamerton.Educational.Engine.Neurons;

/// <summary>Read-only weight bindings of one block from one explicit parameter generation.</summary>
internal readonly record struct NeuronWeightsBinding(
    ParameterGenerationId Generation,
    TensorView Up,
    TensorView Gate,
    TensorView Down
);

/// <summary>A neuron's current numbers as typed borrowed views, never copied or persistently rebound.</summary>
[DebuggerDisplay(
    "block {Neuron.BlockNumber}, neuron {Neuron.IntermediateIndex}, parameters {ParameterCount}, generation {Generation}"
)]
internal readonly struct NeuronView
{
    [DebuggerBrowsable(DebuggerBrowsableState.Never)]
    private readonly NeuronWeightsBinding weights;

    internal NeuronView(Neuron neuron, NeuronWeightsBinding weights)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(neuron.IntermediateIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((ulong)neuron.IntermediateIndex, weights.Up.Shape[0]);
        Neuron = neuron;
        this.weights = weights;
    }

    internal Neuron Neuron { get; }
    internal ParameterGenerationId Generation => weights.Generation;
    internal ulong ParameterCount =>
        weights.Up.ElementDType switch
        {
            ElementDType.Binary32 => CountWeights(TypedWeights<float>()),
            ElementDType.BFloat16 => CountWeights(TypedWeights<BFloat16>()),
            _ => throw new ParameterRegistryException("Neuron weights require an admitted compute-storage dtype."),
        };

    [DebuggerBrowsable(DebuggerBrowsableState.Never)]
    internal NeuronWeightsBinding Binding => weights;
    internal NeuronWeights Weights =>
        weights.Up.ElementDType switch
        {
            ElementDType.Binary32 => new Binary32NeuronWeights(TypedWeights<float>()),
            ElementDType.BFloat16 => new BFloat16NeuronWeights(TypedWeights<BFloat16>()),
            _ => throw new ParameterRegistryException("Neuron weights require an admitted compute-storage dtype."),
        };

    internal NeuronWeightViews<StorageElement> TypedWeights<StorageElement>()
        where StorageElement : unmanaged
    {
        return new NeuronWeightViews<StorageElement>(
            new ReadOnlyMatrixRow<StorageElement>(weights.Up, Neuron.IntermediateIndex).Values,
            new ReadOnlyMatrixRow<StorageElement>(weights.Gate, Neuron.IntermediateIndex).Values,
            new ReadOnlyMatrixColumn<StorageElement>(weights.Down, Neuron.IntermediateIndex)
        );
    }

    private static ulong CountWeights<StorageElement>(NeuronWeightViews<StorageElement> views)
        where StorageElement : unmanaged
    {
        return checked((ulong)views.UpRow.Length + (ulong)views.GateRow.Length + (ulong)views.DownColumn.Count);
    }

    internal NeuronInspection Inspect(ActivationCache cache, int batchIndex, GradientRegistry? gradients = null)
    {
        if (
            cache.ParameterGenerationId != Generation
            || gradients is not null && gradients.SourceParameterGenerationId != Generation
        )
        {
            throw new ParameterRegistryException("Neuron inspection requires the matching parameter generation.");
        }

        ArgumentOutOfRangeException.ThrowIfNegative(batchIndex);
        BlockActivationRecord record = cache.Blocks[Neuron.BlockNumber];
        float up = TensorText.Read(record.UpProjection, batchIndex, Neuron.IntermediateIndex);
        float gate = TensorText.Read(record.GateProjection, batchIndex, Neuron.IntermediateIndex);
        float activation = TensorText.Read(record.GatedActivation, batchIndex, Neuron.IntermediateIndex);
        return new NeuronInspection(this, batchIndex, up, gate, activation, gradients);
    }
}

internal readonly record struct NeuronWeightViews<StorageElement>(
    ReadOnlyMemory<StorageElement> UpRow,
    ReadOnlyMemory<StorageElement> GateRow,
    ReadOnlyMatrixColumn<StorageElement> DownColumn
)
    where StorageElement : unmanaged;

/// <summary>Debugger-visible borrowed slices; the physical dtype is explicit, never boxed as object.</summary>
internal closed record NeuronWeights;

internal sealed record Binary32NeuronWeights(NeuronWeightViews<float> Values) : NeuronWeights;

internal sealed record BFloat16NeuronWeights(NeuronWeightViews<BFloat16> Values) : NeuronWeights;

/// <summary>
/// Stored signals and optional stored gradient slices of the same pass; no derivatives are recomputed.
/// </summary>
[DebuggerDisplay(
    "neuron {View.Neuron.IntermediateIndex}: up {UpProjection}, gate {GateProjection}, activation {GatedActivation}"
)]
internal sealed record NeuronInspection(
    NeuronView View,
    int BatchIndex,
    float UpProjection,
    float GateProjection,
    float GatedActivation,
    GradientRegistry? Gradients
)
{
    internal NeuronWeightViews<float>? ParameterGradients
    {
        get
        {
            if (Gradients is null)
            {
                return null;
            }

            Neuron neuron = View.Neuron;
            return new NeuronWeightViews<float>(
                new ReadOnlyMatrixRow<float>(
                    Gradients.GetTensor(neuron.ParameterNames.UpProjection),
                    neuron.IntermediateIndex
                ).Values,
                new ReadOnlyMatrixRow<float>(
                    Gradients.GetTensor(neuron.ParameterNames.GateProjection),
                    neuron.IntermediateIndex
                ).Values,
                new ReadOnlyMatrixColumn<float>(
                    Gradients.GetTensor(neuron.ParameterNames.DownProjection),
                    neuron.IntermediateIndex
                )
            );
        }
    }
}
