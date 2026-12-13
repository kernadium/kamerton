using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Kernels;

/// <summary>Branch-stable SiLU with fp32 evaluation and typed activation stores.</summary>
internal static class SiluKernel
{
    internal static FloatTensor<TStorage> Forward<TStorage>(FloatTensor<TStorage> gateProjection, int maximumDegree = 0)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(gateProjection);
        KernelGuard.RequireFinite(gateProjection, "SiLU input");
        SimdExecution.RequireAvailable();
        TStorage[] output = FloatTensor<TStorage>.Allocate(gateProjection.Shape, "SiLU result");
        TransformTensor<TStorage>(gateProjection, null, output.AsMemory(), backward: false, maximumDegree);
        return FloatTensor<TStorage>.TakeOwnership(output, gateProjection.Shape, "SiLU result");
    }

    internal static FloatTensor<TStorage> Backward<TStorage>(
        FloatTensor<TStorage> gateProjection,
        FloatTensor<TStorage> resultGradient,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireSameShape(gateProjection, resultGradient, "SiLU backward");
        KernelGuard.RequireFinite(gateProjection, "SiLU-backward gate projection");
        KernelGuard.RequireFinite(resultGradient, "SiLU-backward result gradient");
        SimdExecution.RequireAvailable();
        TStorage[] output = FloatTensor<TStorage>.Allocate(gateProjection.Shape, "SiLU input gradient");
        TransformTensor(gateProjection, resultGradient, output.AsMemory(), backward: true, maximumDegree);
        return FloatTensor<TStorage>.TakeOwnership(output, gateProjection.Shape, "SiLU input gradient");
    }

    private static void TransformTensor<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage>? gradient,
        Memory<TStorage> destination,
        bool backward,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (input.Shape.Rank < 2)
        {
            Transform(input.Values, gradient is null ? [] : gradient.Values, destination.Span, backward);
            return;
        }
        int rowCount = checked((int)input.Shape[0]);
        int rowWidth = rowCount == 0 ? 0 : checked((int)(input.Shape.ElementCount / (ulong)rowCount));
        if (ParallelRowExecution.EffectiveElementwiseDegree(rowCount, rowWidth, maximumDegree) <= 1)
        {
            Transform(input.Values, gradient is null ? [] : gradient.Values, destination.Span, backward);
            return;
        }
        TransformTensorParallel(
            input.BorrowMemory(),
            gradient is null ? ReadOnlyMemory<TStorage>.Empty : gradient.BorrowMemory(),
            destination,
            rowCount,
            rowWidth,
            backward,
            maximumDegree
        );
    }

    private static void TransformTensorParallel<TStorage>(
        ReadOnlyMemory<TStorage> inputMemory,
        ReadOnlyMemory<TStorage> gradientMemory,
        Memory<TStorage> destination,
        int rowCount,
        int rowWidth,
        bool backward,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParallelRowExecution.ForEachElementwise(
            rowCount,
            rowWidth,
            row =>
            {
                int offset = checked(row * rowWidth);
                Transform(
                    inputMemory.Span.Slice(offset, rowWidth),
                    backward ? gradientMemory.Span.Slice(offset, rowWidth) : [],
                    destination.Span.Slice(offset, rowWidth),
                    backward
                );
            },
            maximumDegree
        );
    }

    private static void Transform<TStorage>(
        ReadOnlySpan<TStorage> input,
        ReadOnlySpan<TStorage> gradient,
        Span<TStorage> destination,
        bool backward
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        Span<float> factors = stackalloc float[SimdExecution.LaneCount];
        int vectorEnd = input.Length - (input.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            SimdFloatVector values = SimdFloatingStorage<TStorage>.LoadVector(input[index..]);
            // One store of the register, then the same per-lane factor: indexing the register's lanes in a loop
            // stored the whole register to the stack for every lane.
            values.CopyTo(factors);
            for (int lane = 0; lane < SimdExecution.LaneCount; lane++)
            {
                factors[lane] = EvaluateFactor(factors[lane], backward);
            }

            SimdFloatVector result = backward ? SimdFloatingStorage<TStorage>.LoadVector(gradient[index..]) : values;
            SimdFloatingStorage<TStorage>.StoreVector(result * new SimdFloatVector(factors), destination[index..]);
        }

        for (; index < input.Length; index++)
        {
            float value = SimdFloatingStorage<TStorage>.Load(input[index]);
            float result = backward ? SimdFloatingStorage<TStorage>.Load(gradient[index]) : value;
            SimdFloatingStorage<TStorage>.Store(result * EvaluateFactor(value, backward), destination, index);
        }
    }

    private static float EvaluateFactor(float value, bool backward)
    {
        float sigmoid = Sigmoid(value);
        return backward ? Derivative(value, sigmoid) : sigmoid;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static SimdFloatVector SigmoidVector(SimdFloatVector values, Span<float> scratch)
    {
        // One store of the register, then the same per-lane sigmoid: indexing the register's lanes in a loop
        // stored the whole register to the stack for every lane.
        values.CopyTo(scratch);
        for (int lane = 0; lane < SimdExecution.LaneCount; lane++)
        {
            scratch[lane] = Sigmoid(scratch[lane]);
        }

        return new SimdFloatVector(scratch);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void SigmoidAndDerivativeVectors(
        SimdFloatVector values,
        Span<float> sigmoidScratch,
        Span<float> derivativeScratch,
        out SimdFloatVector sigmoid,
        out SimdFloatVector derivative
    )
    {
        values.CopyTo(sigmoidScratch);
        for (int lane = 0; lane < SimdExecution.LaneCount; lane++)
        {
            float gateValue = sigmoidScratch[lane];
            float gateSigmoid = Sigmoid(gateValue);
            sigmoidScratch[lane] = gateSigmoid;
            derivativeScratch[lane] = Derivative(gateValue, gateSigmoid);
        }

        sigmoid = new SimdFloatVector(sigmoidScratch);
        derivative = new SimdFloatVector(derivativeScratch);
    }

    // Inlined into the element loops that call it once per value.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Sigmoid(float value)
    {
        float exponential = value >= 0.0F ? MathF.Exp(-value) : MathF.Exp(value);
        return value >= 0.0F ? 1.0F / (1.0F + exponential) : exponential / (1.0F + exponential);
    }

    internal static float Derivative(float value, float sigmoid)
    {
        return sigmoid + (value * sigmoid * (1.0F - sigmoid));
    }
}
