using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.Contracts.Configuration;

/// <summary>OPT-STATE-001 neuron-local blocks; orientation never changes codec membership.</summary>
internal sealed class MuonBlockLayout
{
    // Contract: each block is at most256 model indices within one neuron's matrix slice.
    internal const int BlockSize = 256;

    internal MuonBlockLayout(IGraphParameterMetadata descriptor)
    {
        if (!Owns(descriptor) || descriptor.Shape.Rank != 2 || descriptor.BlockOrdinal is null or < 0)
        {
            throw new OptimizerException("Muon requires an authenticated block up, gate or down matrix.");
        }
        Down = descriptor.GraphRole == GraphParameterRole.BlockDownProjectionWeight;
        ModelWidth = checked((int)descriptor.Shape[Down ? 0 : 1]);
        NeuronCount = checked((int)descriptor.Shape[Down ? 1 : 0]);
        BlocksPerNeuron = checked(((ModelWidth - 1) / BlockSize) + 1);
        ScaleCount = checked(NeuronCount * BlocksPerNeuron);
        ScaleShape = Down
            ? new TensorShape([(ulong)BlocksPerNeuron, (ulong)NeuronCount])
            : new TensorShape([(ulong)NeuronCount, (ulong)BlocksPerNeuron]);
    }

    internal bool Down { get; }
    internal int ModelWidth { get; }
    internal int NeuronCount { get; }
    internal int BlocksPerNeuron { get; }
    internal int ScaleCount { get; }
    internal TensorShape ScaleShape { get; }

    internal static bool Owns(IGraphParameterMetadata descriptor) =>
        descriptor.GraphRole
            is GraphParameterRole.BlockUpProjectionWeight
                or GraphParameterRole.BlockGateProjectionWeight
                or GraphParameterRole.BlockDownProjectionWeight;

    internal int Element(int neuron, int modelIndex) =>
        Down ? checked((modelIndex * NeuronCount) + neuron) : checked((neuron * ModelWidth) + modelIndex);

    internal int Scale(int neuron, int block) =>
        Down ? checked((block * NeuronCount) + neuron) : checked((neuron * BlocksPerNeuron) + block);

    internal int BlockLength(int block) => Math.Min(BlockSize, ModelWidth - checked(block * BlockSize));
}
