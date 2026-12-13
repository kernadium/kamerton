using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Kamerton.DataTypes;

namespace Kamerton.Optimized.Kernels.Kernel;

/// <summary>Checked preconditions for dotnet_optimized's resolved floating-point storage route.</summary>
internal static class KernelGuard
{
    internal static void RequireDestination(int actualCount, int expectedCount, string role)
    {
        if (actualCount != expectedCount)
        {
            throw new KernelException(
                KernelException.ShapeMismatch,
                role + " destination length must equal its result extent."
            );
        }
    }

    internal static void RequireFinite<TStorage>(FloatTensor<TStorage> tensor, string role)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(tensor);
        RequireFinite(tensor.Values, role);
    }

    internal static void RequireFinite(ReadOnlySpan<float> values, string role)
    {
        RequireFinite<float>(values, role);
    }

    // Optimized at its first call: every kernel input and result of a forward is scanned by this loop, and
    // tiered compilation kept it unoptimized for seconds in a fresh process.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void RequireFinite<TStorage>(ReadOnlySpan<TStorage> values, string role)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        bool hasNonFinite;
        if (typeof(TStorage) == typeof(float))
        {
            hasNonFinite = FiniteSpanValidation.ContainsNonFinite(MemoryMarshal.Cast<TStorage, float>(values));
        }
        else if (typeof(TStorage) == typeof(BFloat16))
        {
            hasNonFinite = FiniteSpanValidation.ContainsNonFinite(MemoryMarshal.Cast<TStorage, BFloat16>(values));
        }
        else
        {
            hasNonFinite = ContainsNonFiniteScalar(values);
        }

        if (hasNonFinite)
        {
            string storageType = typeof(TStorage) == typeof(float) ? "fp32" : "bf16";
            throw new KernelException(
                KernelException.NonFinite,
                $"{role} must contain only finite {storageType} values."
            );
        }
    }

    private static bool ContainsNonFiniteScalar<TStorage>(ReadOnlySpan<TStorage> values)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        foreach (TStorage value in values)
        {
            if (!TStorage.IsFinite(value))
            {
                return true;
            }
        }

        return false;
    }

    internal static void RequireFinite(float value, string role)
    {
        if (!float.IsFinite(value))
        {
            throw new KernelException(KernelException.NonFinite, $"{role} must be a finite fp32 value.");
        }
    }

    internal static void RequireRank<TStorage>(FloatTensor<TStorage> tensor, int rank, string role)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (tensor.Shape.Rank != rank)
        {
            throw new KernelException(KernelException.RankMismatch, $"{role} must have rank {rank}.");
        }
    }

    internal static void RequireSameShape<TStorage>(
        FloatTensor<TStorage> left,
        FloatTensor<TStorage> right,
        string role
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        if (left.Shape != right.Shape)
        {
            throw new KernelException(KernelException.ShapeMismatch, $"{role} tensors must have identical shapes.");
        }
    }

    internal static void RequireNonempty<TStorage>(FloatTensor<TStorage> tensor, string role)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (tensor.Shape.ElementCount == 0)
        {
            throw new KernelException(KernelException.EmptyTensor, $"{role} must contain at least one element.");
        }
    }
}
