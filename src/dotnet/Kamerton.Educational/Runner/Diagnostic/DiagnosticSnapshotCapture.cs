using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Runner.Diagnostic;

internal static class DiagnosticSnapshotCapture
{
    internal static DiagnosticNumericSeries Series(TensorView tensor)
    {
        return new DiagnosticNumericSeries(CaptureValues(tensor));
    }

    internal static DiagnosticNumericMatrix Matrix(TensorView tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (tensor.Shape.Rank != 2)
        {
            throw new DiagnosticException("Diagnostic matrix evidence must have rank two.");
        }

        return new DiagnosticNumericMatrix(
            checked((int)tensor.Shape[0]),
            checked((int)tensor.Shape[1]),
            CaptureValues(tensor)
        );
    }

    private static double[] CaptureValues(TensorView tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        double[] values = new double[checked((int)tensor.Shape.ElementCount)];
        switch (tensor.ElementDType)
        {
            case ElementDType.Binary32:
                CopyLogical<float>(tensor, values, static value => value);
                break;
            case ElementDType.BFloat16:
                CopyLogical<BFloat16>(tensor, values, static value => (float)value);
                break;
            default:
                throw new DiagnosticException("Diagnostic tensors require fp32 or bf16 numeric storage.");
        }

        return values;
    }

    private static void CopyLogical<TElement>(
        TensorView source,
        Span<double> destination,
        Func<TElement, double> convert
    )
        where TElement : unmanaged
    {
        Span<ulong> indices = stackalloc ulong[source.Shape.Rank];
        for (int valueIndex = 0; valueIndex < destination.Length; valueIndex++)
        {
            ulong remaining = checked((ulong)valueIndex);
            for (int axis = indices.Length - 1; axis >= 0; axis--)
            {
                ulong dimension = source.Shape[axis];
                indices[axis] = remaining % dimension;
                remaining /= dimension;
            }

            destination[valueIndex] = convert(source.ReadValue<TElement>(indices));
        }
    }
}
