using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Tests.Tensor.View;

internal static class KernelTestInputs
{
    internal static TensorView BFloat16Bits(ushort[] bits, params ulong[] dimensions)
    {
        BFloat16[] storage = [.. bits.Select(BitConverter.UInt16BitsToBFloat16)];
        return TensorView.AdmitContiguous(storage, new TensorShape(dimensions), ElementDType.BFloat16);
    }

    internal static TensorView BFloat16Tensor(float[] values, params ulong[] dimensions)
    {
        BFloat16[] storage = [.. values.Select(value => BFloat16KernelStorage.Store(value, "test operand"))];
        return TensorView.AdmitContiguous(storage, new TensorShape(dimensions), ElementDType.BFloat16);
    }

    internal static TensorView Binary32(float[] values, params ulong[] dimensions)
    {
        return TensorView.AdmitContiguous(values, new TensorShape(dimensions), ElementDType.Binary32);
    }

    internal static TensorView Binary32Scalar(float value)
    {
        return Binary32([value]);
    }

    internal static TensorView Binary32View(
        float[] storage,
        ulong[] dimensions,
        ulong[] strides,
        ulong offset,
        byte[] axisOrder,
        byte[] sourceAxes
    )
    {
        ulong[] steps = new ulong[dimensions.Length];
        Array.Fill(steps, 1UL);
        return TensorView.Admit(
            storage,
            new TensorShape(dimensions),
            strides,
            offset,
            checked((ulong)storage.LongLength),
            axisOrder,
            new NormalizedLayoutTransform(sourceAxes, steps),
            ElementDType.Binary32
        );
    }

    internal static ValidatedExecutionConfiguration BFloat16Execution()
    {
        return new ValidatedExecutionConfiguration(EducationalExecutionProfile.Bfloat16Conformance);
    }

    internal static ValidatedExecutionConfiguration Binary32Execution()
    {
        return new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic);
    }

    internal static (
        TensorView Input,
        TensorView Weight,
        TensorView ResultGradient
    ) NoncanonicalBinary32BackwardInputs()
    {
        return (
            Binary32([1F, 3F, 2F, 4F], 2, 2).TransposeRankTwo(),
            Binary32View([99F, 1F, 2F, 3F, 4F], [2, 2], [2, 1], 1, [0, 1], [0, 1]),
            Binary32View([1F, 2F, 99F, 3F, 4F], [2, 2], [3, 1], 0, [0, 1], [0, 1])
        );
    }
}
