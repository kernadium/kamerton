using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Engine-owned immutable full-precision Muon momentum, with no AdamW second moment.</summary>
internal sealed class MuonBinary32MomentumStorage : OptimizerMomentStorage
{
    private readonly float[] values;

    private MuonBinary32MomentumStorage(TensorShape shape, float[] values)
        : base(shape)
    {
        this.values = values;
    }

    internal ReadOnlySpan<float> Values => values;

    internal static MuonBinary32MomentumStorage Fresh(ParameterShapeDescriptor descriptor)
    {
        return Create(
            descriptor,
            new float[OptimizerArrayAllocation.RequireLength(descriptor.Shape.ElementCount, "Muon momentum")]
        );
    }

    internal static MuonBinary32MomentumStorage Create(ParameterShapeDescriptor descriptor, ReadOnlySpan<float> values)
    {
        _ = new MuonBlockLayout(descriptor);
        if ((ulong)values.Length != descriptor.Shape.ElementCount)
        {
            throw new OptimizerException("Muon momentum element count differs from its matrix.");
        }
        foreach (float value in values)
        {
            DataTypeOperations.ValidateFinite(value, "Muon momentum");
        }
        return new MuonBinary32MomentumStorage(descriptor.Shape, values.ToArray());
    }
}
