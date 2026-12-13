using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Semantic role of one optimizer-owned state record.</summary>
internal enum OptimizerStateRecordRole
{
    Binary32FirstMoment,
    Binary32SecondMoment,
    Q8FirstMomentCode,
    Q8FirstMomentScale,
    Q8SecondMomentCode,
    Q8SecondMomentScale,
    FirstBetaProduct,
    SecondBetaProduct,
    UpdateCount,
    Binary32MuonMomentum,
    MuonMomentumCode,
    MuonMomentumScale,
}

/// <summary>Representation-only description of one optimizer-owned state record.</summary>
internal sealed class OptimizerStateRecordDescriptor
{
    internal OptimizerStateRecordDescriptor(
        string name,
        ElementDType dtype,
        TensorShape shape,
        OptimizerStateRecordRole role,
        int parameterIndex
    )
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        DType = dtype;
        Shape = shape ?? throw new ArgumentNullException(nameof(shape));
        Role = role;
        ParameterIndex = parameterIndex;
    }

    internal ElementDType DType { get; }

    internal string Name { get; }

    internal int ParameterIndex { get; }

    internal OptimizerStateRecordRole Role { get; }

    internal TensorShape Shape { get; }
}
