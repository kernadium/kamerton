using System;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Kernels.SwiGlu;

/// <summary>Stored raw signals borrowed by one compound SwiGLU evaluation.</summary>
internal readonly ref struct SwiGluInputs<StorageElement>
    where StorageElement : unmanaged
{
    internal SwiGluInputs(TensorView upProjection, TensorView gateProjection)
    {
        UpProjection = upProjection;
        GateProjection = gateProjection;
        UpStorage = upProjection.GetReadOnlyStorage<StorageElement>();
        GateStorage = gateProjection.GetReadOnlyStorage<StorageElement>();
    }

    internal TensorView UpProjection { get; }
    internal TensorView GateProjection { get; }
    internal ReadOnlySpan<StorageElement> UpStorage { get; }
    internal ReadOnlySpan<StorageElement> GateStorage { get; }
}

/// <summary>Matching raw signals and arriving output gradient, bound once for the split.</summary>
internal readonly ref struct SwiGluBackwardInputs<StorageElement>
    where StorageElement : unmanaged
{
    internal SwiGluBackwardInputs(TensorView upProjection, TensorView gateProjection, TensorView resultGradient)
    {
        Signals = new SwiGluInputs<StorageElement>(upProjection, gateProjection);
        ResultGradient = resultGradient;
        GradientStorage = resultGradient.GetReadOnlyStorage<StorageElement>();
    }

    internal SwiGluInputs<StorageElement> Signals { get; }
    internal TensorView ResultGradient { get; }
    internal ReadOnlySpan<StorageElement> GradientStorage { get; }
}
