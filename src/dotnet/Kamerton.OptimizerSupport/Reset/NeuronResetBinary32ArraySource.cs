using System;
using System.IO;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>Stable bounded byte view over one privately captured fp32 reset slice.</summary>
internal sealed class NeuronResetBinary32ArraySource : IOptimizerBoundedByteSource
{
    private readonly float[] values;

    internal NeuronResetBinary32ArraySource(ReadOnlySpan<float> source)
    {
        values = source.ToArray();
        foreach (float value in values)
        {
            DataTypeOperations.ValidateFinite(value, "Reset tensor source value");
        }
    }

    public ulong ByteCount => checked((ulong)values.LongLength * sizeof(float));

    public Stream OpenSource()
    {
        return new NeuronResetBinary32ArrayReadStream(values, ByteCount);
    }
}
