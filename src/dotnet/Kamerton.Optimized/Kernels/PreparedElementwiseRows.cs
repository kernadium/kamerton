using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Kernels;

/// <summary>
/// Reusable scheduler and bound row delegates for zero-allocation parallel elementwise prediction.
/// The execution owner's operation lock protects these bindings before the scheduler starts.
/// </summary>
internal sealed class PreparedElementwiseRows<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly int batchSize;
    private readonly int width;
    private readonly PreparedRowExecution? execution;
    private readonly Action<int> runRmsNorm;
    private readonly Action<int> runSwiGlu;
    private readonly Action<int> runResidual;

    private ReadOnlyMemory<TStorage> firstInput;
    private ReadOnlyMemory<TStorage> secondInput;
    private Memory<TStorage> destination;
    private Memory<float> meanSquare;
    private Memory<float> inverseRootMeanSquare;
    private float epsilon;

    internal PreparedElementwiseRows(int batchSize, int width, int maximumDegree = 0)
    {
        this.batchSize = batchSize;
        this.width = width;
        int degree = ParallelRowExecution.EffectiveElementwiseDegree(batchSize, width, maximumDegree);
        execution = degree > 1 ? new PreparedRowExecution(batchSize, degree) : null;
        runRmsNorm = ExecuteRmsNormRow;
        runSwiGlu = ExecuteSwiGluRow;
        runResidual = ExecuteResidualRow;
    }

    internal void RunRmsNorm(
        ReadOnlyMemory<TStorage> residualStream,
        ReadOnlyMemory<TStorage> normalizationScale,
        float computeEpsilon,
        Memory<TStorage> normalized,
        Memory<float> meanSquareDestination,
        Memory<float> inverseDestination
    )
    {
        if (execution is null)
        {
            SimdRmsNormExecution.Forward(
                residualStream.Span,
                batchSize,
                width,
                normalizationScale.Span,
                computeEpsilon,
                normalized.Span,
                meanSquareDestination.Span,
                inverseDestination.Span
            );
            return;
        }
        SimdExecution.RequireAvailable();
        SimdRmsNormExecution.RequireForwardExtents(
            residualStream.Span,
            batchSize,
            width,
            normalizationScale.Span,
            normalized.Span,
            meanSquareDestination.Span,
            inverseDestination.Span
        );
        firstInput = residualStream;
        secondInput = normalizationScale;
        epsilon = computeEpsilon;
        destination = normalized;
        meanSquare = meanSquareDestination;
        inverseRootMeanSquare = inverseDestination;
        try
        {
            execution.Run(runRmsNorm);
        }
        finally
        {
            ClearBindings();
        }
    }

    internal void RunSwiGlu(
        ReadOnlyMemory<TStorage> upProjection,
        ReadOnlyMemory<TStorage> gateProjection,
        Memory<TStorage> output
    )
    {
        RequireOutputLength(output.Length);
        if (execution is null)
        {
            SwiGluKernel.ForwardValues(upProjection.Span, gateProjection.Span, output.Span);
            return;
        }
        firstInput = upProjection;
        secondInput = gateProjection;
        destination = output;
        try
        {
            execution.Run(runSwiGlu);
        }
        finally
        {
            ClearBindings();
        }
    }

    internal void RunResidual(
        ReadOnlyMemory<TStorage> residualStream,
        ReadOnlyMemory<TStorage> blockDelta,
        Memory<TStorage> output
    )
    {
        RequireOutputLength(output.Length);
        if (execution is null)
        {
            SimdExecution.Add(residualStream.Span, blockDelta.Span, output.Span);
            return;
        }
        firstInput = residualStream;
        secondInput = blockDelta;
        destination = output;
        try
        {
            execution.Run(runResidual);
        }
        finally
        {
            ClearBindings();
        }
    }

    private void RequireOutputLength(int length)
    {
        if (length != checked(batchSize * width))
        {
            throw new KernelException(
                KernelException.ShapeMismatch,
                "Prepared elementwise output does not match its row geometry."
            );
        }
    }

    private void ExecuteRmsNormRow(int batch)
    {
        SimdRmsNormExecution.ForwardRow(
            firstInput.Span,
            batch,
            width,
            secondInput.Span,
            epsilon,
            destination.Span,
            meanSquare.Span,
            inverseRootMeanSquare.Span
        );
    }

    private void ExecuteSwiGluRow(int batch)
    {
        int offset = checked(batch * width);
        SwiGluKernel.ForwardValues(
            firstInput.Span.Slice(offset, width),
            secondInput.Span.Slice(offset, width),
            destination.Span.Slice(offset, width)
        );
    }

    private void ExecuteResidualRow(int batch)
    {
        int offset = checked(batch * width);
        SimdExecution.Add(
            firstInput.Span.Slice(offset, width),
            secondInput.Span.Slice(offset, width),
            destination.Span.Slice(offset, width)
        );
    }

    private void ClearBindings()
    {
        firstInput = default;
        secondInput = default;
        destination = default;
        meanSquare = default;
        inverseRootMeanSquare = default;
        epsilon = 0.0F;
    }
}
