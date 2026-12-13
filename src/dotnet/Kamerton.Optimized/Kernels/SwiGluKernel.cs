using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Kernels;

/// <summary>Compound SIMD SwiGLU with raw gates and one store per declared result.</summary>
internal static class SwiGluKernel
{
    // The checks' role names are built once: they run on every forward, and building them per call
    // allocated about 0.8 KB of strings per forward.
    private static readonly OperandRoles ForwardRoles = new("SwiGLU");
    private static readonly OperandRoles BackwardRoles = new("SwiGLU backward");

    internal static FloatTensor<TStorage> Forward<TStorage>(
        FloatTensor<TStorage> upProjection,
        FloatTensor<TStorage> gateProjection,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireOperands(upProjection, gateProjection, ForwardRoles);
        TStorage[] output = FloatTensor<TStorage>.Allocate(upProjection.Shape, "SwiGLU result");
        ForwardRows(upProjection, gateProjection, output.AsMemory(), maximumDegree);
        return FloatTensor<TStorage>.TakeOwnership(output, upProjection.Shape, "SwiGLU result");
    }

    internal static void ForwardInto<TStorage>(
        FloatTensor<TStorage> upProjection,
        FloatTensor<TStorage> gateProjection,
        Memory<TStorage> destination,
        int maximumDegree = 0,
        PreparedElementwiseRows<TStorage>? prepared = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireOperands(upProjection, gateProjection, ForwardRoles);
        KernelGuard.RequireDestination(
            destination.Length,
            checked((int)upProjection.Shape.ElementCount),
            "SwiGLU result"
        );
        if (prepared is not null && maximumDegree == 0)
        {
            prepared.RunSwiGlu(upProjection.BorrowMemory(), gateProjection.BorrowMemory(), destination);
        }
        else
        {
            ForwardRows(upProjection, gateProjection, destination, maximumDegree);
        }
        KernelGuard.RequireFinite<TStorage>(destination.Span, "SwiGLU result");
    }

    internal static SwiGluBackwardResult<TStorage> Backward<TStorage>(
        FloatTensor<TStorage> upProjection,
        FloatTensor<TStorage> gateProjection,
        FloatTensor<TStorage> resultGradient,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireOperands(upProjection, gateProjection, BackwardRoles);
        KernelGuard.RequireSameShape(upProjection, resultGradient, "SwiGLU backward");
        KernelGuard.RequireFinite(resultGradient, "SwiGLU-backward result gradient");
        TStorage[] upGradient = FloatTensor<TStorage>.Allocate(upProjection.Shape, "SwiGLU up gradient");
        TStorage[] gateGradient = FloatTensor<TStorage>.Allocate(upProjection.Shape, "SwiGLU gate gradient");
        int batchSize = checked((int)upProjection.Shape[0]);
        int width = checked((int)upProjection.Shape[1]);
        if (ParallelRowExecution.EffectiveElementwiseDegree(batchSize, width, maximumDegree) <= 1)
        {
            BackwardValues(upProjection.Values, gateProjection.Values, resultGradient.Values, upGradient, gateGradient);
        }
        else
        {
            BackwardParallel(
                upProjection.BorrowMemory(),
                gateProjection.BorrowMemory(),
                resultGradient.BorrowMemory(),
                upGradient,
                gateGradient,
                batchSize,
                width,
                maximumDegree
            );
        }
        return new SwiGluBackwardResult<TStorage>(
            FloatTensor<TStorage>.TakeOwnership(upGradient, upProjection.Shape, "SwiGLU up gradient"),
            FloatTensor<TStorage>.TakeOwnership(gateGradient, upProjection.Shape, "SwiGLU gate gradient")
        );
    }

    private static void BackwardParallel<TStorage>(
        ReadOnlyMemory<TStorage> upMemory,
        ReadOnlyMemory<TStorage> gateMemory,
        ReadOnlyMemory<TStorage> gradientMemory,
        TStorage[] upGradient,
        TStorage[] gateGradient,
        int batchSize,
        int width,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParallelRowExecution.ForEachElementwise(
            batchSize,
            width,
            batch =>
            {
                int offset = checked(batch * width);
                BackwardValues(
                    upMemory.Span.Slice(offset, width),
                    gateMemory.Span.Slice(offset, width),
                    gradientMemory.Span.Slice(offset, width),
                    upGradient.AsSpan(offset, width),
                    gateGradient.AsSpan(offset, width)
                );
            },
            maximumDegree
        );
    }

    private static void ForwardRows<TStorage>(
        FloatTensor<TStorage> upProjection,
        FloatTensor<TStorage> gateProjection,
        Memory<TStorage> destination,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int batchSize = checked((int)upProjection.Shape[0]);
        int width = checked((int)upProjection.Shape[1]);
        if (ParallelRowExecution.EffectiveElementwiseDegree(batchSize, width, maximumDegree) <= 1)
        {
            ForwardValues(upProjection.Values, gateProjection.Values, destination.Span);
            return;
        }
        ForwardRowsParallel(
            upProjection.BorrowMemory(),
            gateProjection.BorrowMemory(),
            destination,
            batchSize,
            width,
            maximumDegree
        );
    }

    private static void ForwardRowsParallel<TStorage>(
        ReadOnlyMemory<TStorage> upMemory,
        ReadOnlyMemory<TStorage> gateMemory,
        Memory<TStorage> destination,
        int batchSize,
        int width,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParallelRowExecution.ForEachElementwise(
            batchSize,
            width,
            batch =>
            {
                int offset = checked(batch * width);
                ForwardValues(
                    upMemory.Span.Slice(offset, width),
                    gateMemory.Span.Slice(offset, width),
                    destination.Span.Slice(offset, width)
                );
            },
            maximumDegree
        );
    }

    internal static void ForwardValues<TStorage>(
        ReadOnlySpan<TStorage> up,
        ReadOnlySpan<TStorage> gate,
        Span<TStorage> output
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        Span<float> sigmoid = stackalloc float[SimdExecution.LaneCount];
        int vectorEnd = up.Length - (up.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            SimdFloatVector gates = SimdFloatingStorage<TStorage>.LoadVector(gate[index..]);
            SimdFloatVector silu = gates * SiluKernel.SigmoidVector(gates, sigmoid);
            SimdFloatingStorage<TStorage>.StoreVector(
                SimdFloatingStorage<TStorage>.LoadVector(up[index..]) * silu,
                output[index..]
            );
        }

        for (; index < up.Length; index++)
        {
            float value = SimdFloatingStorage<TStorage>.Load(gate[index]);
            float silu = value * SiluKernel.Sigmoid(value);
            SimdFloatingStorage<TStorage>.Store(SimdFloatingStorage<TStorage>.Load(up[index]) * silu, output, index);
        }
    }

    private static void BackwardValues<TStorage>(
        ReadOnlySpan<TStorage> up,
        ReadOnlySpan<TStorage> gate,
        ReadOnlySpan<TStorage> gradient,
        Span<TStorage> upGradient,
        Span<TStorage> gateGradient
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        Span<float> sigmoid = stackalloc float[SimdExecution.LaneCount];
        Span<float> derivative = stackalloc float[SimdExecution.LaneCount];
        int vectorEnd = up.Length - (up.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            SimdFloatVector gates = SimdFloatingStorage<TStorage>.LoadVector(gate[index..]);
            SiluKernel.SigmoidAndDerivativeVectors(
                gates,
                sigmoid,
                derivative,
                out SimdFloatVector sigmoidVector,
                out SimdFloatVector derivativeVector
            );
            SimdFloatVector upstream = SimdFloatingStorage<TStorage>.LoadVector(gradient[index..]);
            SimdFloatingStorage<TStorage>.StoreVector(upstream * (gates * sigmoidVector), upGradient[index..]);
            SimdFloatVector product = upstream * SimdFloatingStorage<TStorage>.LoadVector(up[index..]);
            SimdFloatingStorage<TStorage>.StoreVector(product * derivativeVector, gateGradient[index..]);
        }

        for (; index < up.Length; index++)
        {
            float value = SimdFloatingStorage<TStorage>.Load(gate[index]);
            float factor = SiluKernel.Sigmoid(value);
            float upstream = SimdFloatingStorage<TStorage>.Load(gradient[index]);
            SimdFloatingStorage<TStorage>.Store(upstream * (value * factor), upGradient, index);
            float product = upstream * SimdFloatingStorage<TStorage>.Load(up[index]);
            SimdFloatingStorage<TStorage>.Store(product * SiluKernel.Derivative(value, factor), gateGradient, index);
        }
    }

    private static void RequireOperands<TStorage>(
        FloatTensor<TStorage> upProjection,
        FloatTensor<TStorage> gateProjection,
        OperandRoles roles
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireRank(upProjection, 2, roles.UpProjection);
        KernelGuard.RequireRank(gateProjection, 2, roles.GateProjection);
        KernelGuard.RequireSameShape(upProjection, gateProjection, roles.Operation);
        KernelGuard.RequireFinite(upProjection, roles.UpProjection);
        KernelGuard.RequireFinite(gateProjection, roles.GateProjection);
        SimdExecution.RequireAvailable();
    }

    /// <summary>The names the operand checks report for one SwiGLU direction.</summary>
    private sealed class OperandRoles(string operation)
    {
        internal string Operation { get; } = operation;

        internal string UpProjection { get; } = operation + " up projection";

        internal string GateProjection { get; } = operation + " gate projection";
    }
}

/// <summary>Fresh gradients for both stored SwiGLU operands.</summary>
internal sealed record SwiGluBackwardResult<TStorage>(
    FloatTensor<TStorage> UpProjectionGradient,
    FloatTensor<TStorage> GateGradient
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;
