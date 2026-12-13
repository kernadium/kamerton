using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Immutable linear-code momentum, with no persistent decoded shadow or second moment.</summary>
internal sealed class MuonMomentumStorage : OptimizerMomentStorage
{
    private readonly byte[] codes;
    private readonly float[] scales;
    private readonly MuonBlockLayout layout;

    private MuonMomentumStorage(ParameterShapeDescriptor descriptor, byte[] codes, float[] scales)
        : base(descriptor.Shape)
    {
        this.codes = codes;
        this.scales = scales;
        layout = new MuonBlockLayout(descriptor);
    }

    internal ReadOnlySpan<byte> Codes => codes;
    internal ReadOnlySpan<float> Scales => scales;

    internal static MuonMomentumStorage Create(
        ParameterShapeDescriptor descriptor,
        ReadOnlySpan<byte> codes,
        ReadOnlySpan<float> scales
    )
    {
        MuonBlockLayout layout = new(descriptor);
        _ = MuonCodebook.Values.Length;
        if ((ulong)codes.Length != descriptor.Shape.ElementCount || scales.Length != layout.ScaleCount)
        {
            throw new OptimizerException("Muon momentum code or rank-two scale count differs.");
        }
        for (int neuron = 0; neuron < layout.NeuronCount; neuron++)
        {
            for (int block = 0; block < layout.BlocksPerNeuron; block++)
            {
                RequireBlock(layout, neuron, block, codes, scales[layout.Scale(neuron, block)]);
            }
        }
        return new MuonMomentumStorage(descriptor, codes.ToArray(), scales.ToArray());
    }

    private static void RequireBlock(
        MuonBlockLayout layout,
        int neuron,
        int block,
        ReadOnlySpan<byte> codes,
        float scale
    )
    {
        DataTypeOperations.ValidateFinite(scale, "Muon momentum scale");
        if (BitConverter.SingleToInt32Bits(scale) < 0)
        {
            throw new OptimizerException("Muon momentum scale is negative or negative zero.");
        }
        bool endpoint = false;
        for (int within = 0; within < layout.BlockLength(block); within++)
        {
            byte code = codes[layout.Element(neuron, checked((block * MuonBlockLayout.BlockSize) + within))];
            if (code == 255 || (scale == 0.0F && code != 127))
            {
                throw new OptimizerException("Muon momentum code is reserved or its zero block is noncanonical.");
            }
            endpoint |= code is 0 or 254;
        }
        if (scale > 0.0F && !endpoint)
        {
            throw new OptimizerException("Positive Muon scale requires an endpoint code.");
        }
    }

    internal static MuonMomentumStorage Fresh(ParameterShapeDescriptor descriptor)
    {
        byte[] codes = new byte[OptimizerArrayAllocation.RequireLength(descriptor.Shape.ElementCount, "Muon codes")];
        Array.Fill(codes, (byte)127);
        return Create(descriptor, codes, new float[new MuonBlockLayout(descriptor).ScaleCount]);
    }

    internal float[] Decode(ParameterShapeDescriptor descriptor)
    {
        RequireDescriptor(descriptor);
        return Decode();
    }

    internal void RequireDescriptor(ParameterShapeDescriptor descriptor)
    {
        MuonBlockLayout expected = new(descriptor);
        if (!Shape.Equals(descriptor.Shape) || expected.Down != layout.Down)
        {
            throw new OptimizerException("Muon stored momentum role or logical shape differs.");
        }
    }

    internal float[] Decode()
    {
        float[] values = new float[codes.Length];
        for (int neuron = 0; neuron < layout.NeuronCount; neuron++)
        {
            for (int modelIndex = 0; modelIndex < layout.ModelWidth; modelIndex++)
            {
                int element = layout.Element(neuron, modelIndex);
                byte code = codes[element];
                values[element] =
                    code == 127
                        ? 0.0F
                        : Binary32Arithmetic.Multiply(
                            scales[layout.Scale(neuron, modelIndex / MuonBlockLayout.BlockSize)],
                            MuonCodebook.Values[code],
                            "Muon decoded momentum"
                        );
            }
        }
        return values;
    }

    internal (float Value, int Block, float Scale, byte Code) Inspect(int element)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(element);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(element, codes.Length);
        int neuron = layout.Down ? element % layout.NeuronCount : element / layout.ModelWidth;
        int modelIndex = layout.Down ? element / layout.NeuronCount : element % layout.ModelWidth;
        int block = layout.Scale(neuron, modelIndex / MuonBlockLayout.BlockSize);
        byte code = codes[element];
        float scale = scales[block];
        float value =
            code == 127
                ? 0.0F
                : Binary32Arithmetic.Multiply(scale, MuonCodebook.Values[code], "Muon inspection momentum");
        return (value, block, scale, code);
    }
}
