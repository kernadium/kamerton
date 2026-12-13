using System.Diagnostics;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Kernels.SwiGlu;

namespace Kamerton.Educational.Engine.Neurons;

/// <summary>One block-intermediate unit, created once and holding addresses rather than parameter values.</summary>
/// <remarks>Each pass supplies its own generation-bound weights and stored signals.</remarks>
[DebuggerDisplay("block {BlockNumber}, neuron {IntermediateIndex}, parameters {ParameterCount}")]
internal sealed class Neuron(NeuronCoordinate coordinate, BlockParameterNames parameterNames)
{
    internal NeuronCoordinate Coordinate { get; } = coordinate;
    internal int BlockNumber => Coordinate.BlockNumber;
    internal int IntermediateIndex => Coordinate.IntermediateIndex;
    internal BlockParameterNames ParameterNames { get; } = parameterNames;

    internal ulong ParameterCount
    {
        get
        {
            ParameterShapePlan plan = ParameterNames.ShapePlan;
            TensorShape up = plan[
                plan.BlockParameterIndex(BlockNumber, GraphParameterRole.BlockUpProjectionWeight)
            ].Shape;
            TensorShape gate = plan[
                plan.BlockParameterIndex(BlockNumber, GraphParameterRole.BlockGateProjectionWeight)
            ].Shape;
            TensorShape down = plan[
                plan.BlockParameterIndex(BlockNumber, GraphParameterRole.BlockDownProjectionWeight)
            ].Shape;
            // My up/gate rows plus my down column; normalization gains and optimizer memory are not weights.
            return checked(up[1] + gate[1] + down[0]);
        }
    }

    internal NeuronView View(NeuronWeightsBinding weights)
    {
        return new NeuronView(this, weights);
    }

    internal float WeightedSum<StorageElement, StorageSemantics>(
        MatrixProductInputs<StorageElement> inputs,
        ulong batchIndex
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        // Up or gate = my row of the selected projection weights dotted with this example.
        // The kernel adds feature products in ascending order; the layer stores the final sum.
        return MatrixMultiplication.Element<StorageElement, StorageSemantics>(
            inputs,
            batchIndex,
            (ulong)IntermediateIndex
        );
    }

    internal float Activate<StorageElement, StorageSemantics>(SwiGluInputs<StorageElement> signals, ulong batchIndex)
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        // Activation = my up signal times my gate signal times sigmoid(my gate signal).
        // Wide intermediates and the final storage boundary remain owned by the SwiGLU kernel.
        return SwiGluForward.Element<StorageElement, StorageSemantics>(signals, batchIndex, (ulong)IntermediateIndex);
    }

    internal void SplitGradient<StorageElement, StorageSemantics>(
        SwiGluBackwardInputs<StorageElement> signals,
        ulong batchIndex,
        FreshMatrixWriter<StorageElement, StorageSemantics> upGradient,
        FreshMatrixWriter<StorageElement, StorageSemantics> gateGradient
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        // Up gradient = arriving gradient times gate times sigmoid(gate).
        // Gate gradient follows the product rule through gate times sigmoid(gate), times up.
        // The kernel stores the up gradient before calculating and storing the gate gradient.
        SwiGluBackward.SplitElement<StorageElement, StorageSemantics>(
            signals,
            batchIndex,
            (ulong)IntermediateIndex,
            upGradient,
            gateGradient
        );
    }

    internal NeuronParameterSlices Slices(int modelWidth, int intermediateWidth)
    {
        // LAYOUT-001/OPT-AGE-001: up/gate rows are contiguous; down is a column, not transposed storage.
        int rowOffset = checked(IntermediateIndex * modelWidth);
        return new NeuronParameterSlices(rowOffset, modelWidth, IntermediateIndex, intermediateWidth, modelWidth);
    }
}

internal readonly record struct NeuronParameterSlices(
    int RowOffset,
    int RowLength,
    int DownColumnOffset,
    int DownColumnStride,
    int DownColumnCount
);
