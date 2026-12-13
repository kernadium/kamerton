using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>
/// Row-partitioned cache-blocked FP32 FMA GEMM entry points for forward projections (X * W^T + b)
/// and input-gradient / matrix multiplies (dY * W), preserving strictly ascending K order.
/// </summary>
internal static class SimdGemmRowBlockedExecution
{
    /// <summary>Returns whether row-major matrix multiply extents admit the packed cache-blocked FMA path.</summary>
    internal static bool ShouldUseBlockedMatrixMultiply(int leftRows, int sharedDimension, int rightColumns) =>
        leftRows >= SimdGemmTileSizes.BlockedBatchThreshold && sharedDimension > 0 && rightColumns > 0;

    /// <summary>Returns whether forward projection extents admit the packed cache-blocked FMA path.</summary>
    internal static bool ShouldUseBlockedForward(int batchSize, int inputWidth, int outputWidth) =>
        batchSize >= SimdGemmTileSizes.BlockedBatchThreshold && inputWidth > 0 && outputWidth > 0;

    /// <summary>Computes C[M, N] = Left[M, K] * Right[K, N] in ascending K FP32 FMA order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExecuteMatrixMultiply<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int rightColumns,
        Memory<TStorage> destination,
        int maximumDegree,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ExecuteMatrixMultiplyWithWidth(
            left,
            leftRows,
            sharedDimension,
            right,
            rightColumns,
            destination,
            maximumDegree,
            useWide: SimdFloatVector.UseWide,
            workspace: workspace
        );
    }

    /// <summary>Width-selectable matrix-multiply entry point for direct wide/portable verification.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExecuteMatrixMultiplyWithWidth<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int rightColumns,
        Memory<TStorage> destination,
        int maximumDegree,
        bool useWide,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ValidateRowGemmEntry(
            left.Length,
            leftRows,
            sharedDimension,
            right.Length,
            rightColumns,
            0,
            destination.Length,
            maximumDegree
        );
        ExecuteRowPartitioned(
            left,
            leftRows,
            sharedDimension,
            right,
            rightColumns,
            default,
            destination,
            maximumDegree,
            rightIsTransposed: false,
            useWide: useWide,
            workspace: workspace
        );
    }

    /// <summary>Computes Y[B, O] = X[B, I] * W^T[I, O] (+ bias[O]) in ascending I FP32 FMA order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExecuteForward<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> weight,
        int outputWidth,
        ReadOnlyMemory<TStorage> bias,
        Memory<TStorage> destination,
        int maximumDegree,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ExecuteForwardWithWidth(
            input,
            batchSize,
            inputWidth,
            weight,
            outputWidth,
            bias,
            destination,
            maximumDegree,
            useWide: SimdFloatVector.UseWide,
            workspace: workspace
        );
    }

    /// <summary>Width-selectable forward projection entry point for direct wide/portable verification.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExecuteForwardWithWidth<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> weight,
        int outputWidth,
        ReadOnlyMemory<TStorage> bias,
        Memory<TStorage> destination,
        int maximumDegree,
        bool useWide,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ValidateRowGemmEntry(
            input.Length,
            batchSize,
            inputWidth,
            weight.Length,
            outputWidth,
            bias.Length,
            destination.Length,
            maximumDegree
        );
        ExecuteRowPartitioned(
            input,
            batchSize,
            inputWidth,
            weight,
            outputWidth,
            bias,
            destination,
            maximumDegree,
            rightIsTransposed: true,
            useWide: useWide,
            workspace: workspace
        );
    }

    /// <summary>Single-worker span entry point for SimdMatrixExecution.Multiply at leftRows &gt;= 8.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExecuteSpanMatrixMultiply<TStorage>(
        ReadOnlySpan<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int rightColumns,
        Span<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using SimdGemmBufferLease lease = SimdGemmWorkspace.Acquire(null, 1);
        SimdGemmRowBlockedDriver.ExecuteOwnerSlice(
            left,
            leftRows,
            sharedDimension,
            right,
            rightColumns,
            default,
            destination,
            owner: 0,
            owners: 1,
            rightIsTransposed: false,
            useWide: SimdFloatVector.UseWide,
            lease.Workers[0]
        );
    }

    /// <summary>Single-worker span entry point for SimdProjectionExecution.ProjectWithBias at batch &gt;= 8.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExecuteSpanForward<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> weight,
        int outputWidth,
        ReadOnlySpan<TStorage> bias,
        Span<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using SimdGemmBufferLease lease = SimdGemmWorkspace.Acquire(null, 1);
        SimdGemmRowBlockedDriver.ExecuteOwnerSlice(
            input,
            batchSize,
            inputWidth,
            weight,
            outputWidth,
            bias,
            destination,
            owner: 0,
            owners: 1,
            rightIsTransposed: true,
            useWide: SimdFloatVector.UseWide,
            lease.Workers[0]
        );
    }

    internal static void ValidateRowGemmEntry(
        int leftLength,
        int rowCount,
        int sharedDimension,
        int rightLength,
        int colCount,
        int biasLength,
        int destinationLength,
        int maximumDegree
    )
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(rowCount, SimdGemmTileSizes.BlockedBatchThreshold);
        ArgumentOutOfRangeException.ThrowIfLessThan(sharedDimension, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(colCount, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(maximumDegree);
        if (
            leftLength < checked((long)rowCount * sharedDimension)
            || rightLength < checked((long)sharedDimension * colCount)
            || destinationLength < checked((long)rowCount * colCount)
        )
        {
            throw new ArgumentException("Row-blocked GEMM buffer length is smaller than required extents.");
        }

        if (biasLength > 0 && biasLength < colCount)
        {
            throw new ArgumentException("Row-blocked GEMM bias buffer length is smaller than outputWidth.");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExecuteRowPartitioned<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int rowCount,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int colCount,
        ReadOnlyMemory<TStorage> bias,
        Memory<TStorage> destination,
        int maximumDegree,
        bool rightIsTransposed,
        bool useWide,
        SimdGemmWorkspace? workspace
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int owners = ParallelRowExecution.EffectiveDegree(rowCount, maximumDegree);
        using SimdGemmBufferLease lease = SimdGemmWorkspace.Acquire(workspace, owners);
        SimdGemmWorkerBuffers[] workerBuffers = lease.Workers;
        lease.RunOwners(owners, owner =>
            SimdGemmRowBlockedDriver.ExecuteOwnerSlice(
                left.Span,
                rowCount,
                sharedDimension,
                right.Span,
                colCount,
                bias.Span,
                destination.Span,
                owner,
                owners,
                rightIsTransposed,
                useWide,
                workerBuffers[owner]
            )
        );
    }
}
