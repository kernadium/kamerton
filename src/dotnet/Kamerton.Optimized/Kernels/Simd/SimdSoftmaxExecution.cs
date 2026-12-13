using System;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Row maximum value and first column achieving that maximum.</summary>
internal readonly record struct SoftmaxRowMaximum(float Maximum, int MaximumColumn);

/// <summary>Shifted exponential normalization denominator and non-maximum exponential sum.</summary>
internal readonly record struct SoftmaxRowExponentials(float Denominator, float NonMaximumSum);

/// <summary>Portable-SIMD stable softmax row primitives around scalar MathF transcendental calls.</summary>
internal static class SimdSoftmaxExecution
{
    internal static SoftmaxRowMaximum FindFirstMaximum<TStorage>(ReadOnlySpan<TStorage> values)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float maximum = Maximum(values);
        for (int index = 0; index < values.Length; index++)
        {
            if (SimdFloatingStorage<TStorage>.Load(values[index]) == maximum)
            {
                return new SoftmaxRowMaximum(maximum, index);
            }
        }

        throw new KernelException(KernelException.NonFinite, "Softmax row maximum must match a finite logit.");
    }

    internal static float Maximum<TStorage>(ReadOnlySpan<TStorage> values)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        float maximum = SimdFloatingStorage<TStorage>.Load(values[0]);
        int vectorEnd = values.Length - (values.Length % SimdExecution.LaneCount);
        int index = 0;
        if (vectorEnd > 0)
        {
            SimdFloatVector vectorMaximum = SimdFloatingStorage<TStorage>.LoadVector(values);
            index = SimdExecution.LaneCount;
            for (; index < vectorEnd; index += SimdExecution.LaneCount)
            {
                vectorMaximum = SimdFloatVector.Max(
                    vectorMaximum,
                    SimdFloatingStorage<TStorage>.LoadVector(values[index..])
                );
            }

            maximum = vectorMaximum.MaxLanesInOrder();
        }

        for (; index < values.Length; index++)
        {
            maximum = MathF.Max(maximum, SimdFloatingStorage<TStorage>.Load(values[index]));
        }

        return maximum;
    }

    internal static SoftmaxRowExponentials FillExponentialsAndSum<TStorage>(
        ReadOnlySpan<TStorage> logits,
        SoftmaxRowMaximum rowMaximum,
        Span<float> exponentials
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // Equations: e_j = exp(z_j - m), S_other = sum_{j != c_max} e_j, Z = 1 + S_other.
        // Zeroing only the first achieving index c_max before the SIMD sum excludes its unit term
        // from S_other; any later tied maximum still contributes 1.0F to S_other.
        for (int index = 0; index < logits.Length; index++)
        {
            float shifted = SimdFloatingStorage<TStorage>.Load(logits[index]) - rowMaximum.Maximum;
            KernelGuard.RequireFinite(shifted, "Softmax shifted logit");
            float exponential = MathF.Exp(shifted);
            KernelGuard.RequireFinite(exponential, "Softmax exponential");
            exponentials[index] = exponential;
        }

        exponentials[rowMaximum.MaximumColumn] = 0.0F;
        float nonMaximumSum = Sum(exponentials[..logits.Length]);
        exponentials[rowMaximum.MaximumColumn] = 1.0F;
        KernelGuard.RequireFinite(nonMaximumSum, "Softmax non-maximum exponential sum");
        // Every e_j >= 0 and finite, so Z = 1.0F + S_other is >= 1.0F whenever finite.
        float denominator = 1.0F + nonMaximumSum;
        KernelGuard.RequireFinite(denominator, "Softmax denominator");
        return new SoftmaxRowExponentials(denominator, nonMaximumSum);
    }

    internal static void Normalize(ReadOnlySpan<float> exponentials, float denominator, Span<float> probability)
    {
        TensorPrimitives.Divide(exponentials, denominator, probability[..exponentials.Length]);
    }

    internal static void CrossEntropyGradient<TStorage>(
        ReadOnlySpan<float> probability,
        int selectedClass,
        float batchDivisor,
        float upstreamGradient,
        Span<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (typeof(TStorage) == typeof(float))
        {
            Span<float> floatDestination = MemoryMarshal.Cast<TStorage, float>(destination[..probability.Length]);
            probability.CopyTo(floatDestination);
            if ((uint)selectedClass < (uint)floatDestination.Length)
            {
                floatDestination[selectedClass] -= 1.0F;
            }

            TensorPrimitives.Divide(floatDestination, batchDivisor, floatDestination);
            TensorPrimitives.Multiply(floatDestination, upstreamGradient, floatDestination);
            return;
        }

        SimdFloatVector vectorDivisor = new(batchDivisor);
        SimdFloatVector vectorUpstream = new(upstreamGradient);
        Span<float> selectedAdjustment = stackalloc float[SimdExecution.LaneCount];
        selectedAdjustment.Clear();
        int vectorEnd = probability.Length - (probability.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            SimdFloatVector result = new(probability[index..]);
            if (selectedClass >= index && selectedClass < index + SimdExecution.LaneCount)
            {
                selectedAdjustment[selectedClass - index] = 1.0F;
                result -= new SimdFloatVector(selectedAdjustment);
            }

            result /= vectorDivisor;
            result *= vectorUpstream;
            SimdFloatingStorage<TStorage>.StoreVector(result, destination[index..]);
        }

        for (; index < probability.Length; index++)
        {
            float difference = probability[index] - (index == selectedClass ? 1.0F : 0.0F);
            SimdFloatingStorage<TStorage>.Store(difference / batchDivisor * upstreamGradient, destination, index);
        }
    }

    private static float Sum(ReadOnlySpan<float> values)
    {
        // Exponentials sum per runtime-width lane, then lanes ascending, then the scalar tail.
        // Register width changes this association; the MathF exponential route is unchanged.
        SimdFloatVector vectorSum = SimdFloatVector.Zero;
        int vectorEnd = values.Length - (values.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            vectorSum += new SimdFloatVector(values[index..]);
        }

        float sum = vectorSum.AddLanesInOrder(0.0F);

        for (; index < values.Length; index++)
        {
            sum += values[index];
        }

        return sum;
    }
}
