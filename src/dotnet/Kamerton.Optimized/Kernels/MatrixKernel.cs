using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Kernels;

/// <summary>Direct row-major multiplication over resolved floating-point storage.</summary>
internal static class MatrixKernel
{
    internal static FloatTensor<TStorage> Multiply<TStorage>(
        FloatTensor<TStorage> left,
        FloatTensor<TStorage> right,
        SimdGemmWorkspace? gemmWorkspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireRank(left, 2, "Matrix-multiplication left operand");
        KernelGuard.RequireRank(right, 2, "Matrix-multiplication right operand");
        if (left.Shape[1] != right.Shape[0])
        {
            throw new KernelException(
                KernelException.DimensionMismatch,
                "Matrix-multiplication shared dimensions must match."
            );
        }

        KernelGuard.RequireFinite(left, "Matrix-multiplication left operand");
        KernelGuard.RequireFinite(right, "Matrix-multiplication right operand");
        TensorShape outputShape = new([left.Shape[0], right.Shape[1]]);
        TStorage[] output = FloatTensor<TStorage>.Allocate(outputShape, "Matrix-multiplication result");
        SimdMatrixExecution.MultiplyRows(
            left.BorrowMemory(),
            checked((int)left.Shape[0]),
            checked((int)left.Shape[1]),
            right.BorrowMemory(),
            checked((int)right.Shape[1]),
            output.AsMemory(),
            workspace: gemmWorkspace
        );
        return FloatTensor<TStorage>.TakeOwnership(output, outputShape, "Matrix-multiplication result");
    }
}
