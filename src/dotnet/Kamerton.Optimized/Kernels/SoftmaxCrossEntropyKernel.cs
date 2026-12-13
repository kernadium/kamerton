using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels;

/// <summary>Typed logits and gradients with fp32 softmax statistics and scalar loss.</summary>
internal static class SoftmaxCrossEntropyKernel
{
    internal static SoftmaxCrossEntropyForwardResult Forward<TStorage>(
        FloatTensor<TStorage> logits,
        UInt32Tensor classIndex,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireShapes(logits, classIndex);
        KernelGuard.RequireFinite(logits, "Softmax-cross-entropy logits");
        ValidateClassIndices(classIndex.Values, checked((uint)logits.Shape[1]));
        int batchSize = checked((int)logits.Shape[0]);
        int outputWidth = checked((int)logits.Shape[1]);
        float[] probability = FloatTensor.Allocate(logits.Shape, "Softmax probability");
        float lossSum = 0.0F;
        // Row equations:
        //   m = max_j z_j (first achieving column c_max), S = sum_{j != c_max} exp(z_j - m), Z = 1 + S
        //   p_c = exp(z_c - m) / Z
        //   L_i = log1p(S) + (m - z_{y_i}),  L = (1 / B) * sum_i L_i
        if (ParallelRowExecution.EffectiveElementwiseDegree(batchSize, outputWidth, maximumDegree) <= 1)
        {
            TensorShape rowShape = new([logits.Shape[1]]);
            float[] exponentials = FloatTensor.Allocate(rowShape, "Softmax row exponentials");
            for (int batch = 0; batch < batchSize; batch++)
            {
                float rowLoss = EvaluateForwardRow(
                    logits.Values,
                    classIndex.Values,
                    batch,
                    outputWidth,
                    exponentials,
                    probability
                );
                lossSum += rowLoss;
                KernelGuard.RequireFinite(lossSum, "Softmax-cross-entropy loss sum");
            }
        }
        else
        {
            lossSum = ForwardParallel(
                logits.BorrowMemory(),
                classIndex.BorrowMemory(),
                batchSize,
                outputWidth,
                probability,
                maximumDegree
            );
        }

        float loss = lossSum / batchSize;
        KernelGuard.RequireFinite(loss, "Softmax-cross-entropy loss");
        return new SoftmaxCrossEntropyForwardResult(
            FloatTensor.Scalar(loss),
            FloatTensor.TakeOwnership(probability, logits.Shape, "Softmax probability")
        );
    }

    private static float ForwardParallel<TStorage>(
        ReadOnlyMemory<TStorage> logitsMemory,
        ReadOnlyMemory<uint> classMemory,
        int batchSize,
        int outputWidth,
        float[] probability,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float[] rowLosses = new float[batchSize];
        ParallelRowExecution.ForEachElementwise(
            batchSize,
            outputWidth,
            batch =>
            {
                float[] exponentials = System.Buffers.ArrayPool<float>.Shared.Rent(outputWidth);
                try
                {
                    rowLosses[batch] = EvaluateForwardRow(
                        logitsMemory.Span,
                        classMemory.Span,
                        batch,
                        outputWidth,
                        exponentials.AsSpan(0, outputWidth),
                        probability
                    );
                }
                finally
                {
                    System.Buffers.ArrayPool<float>.Shared.Return(exponentials);
                }
            },
            maximumDegree
        );
        float lossSum = 0.0F;
        for (int batch = 0; batch < batchSize; batch++)
        {
            lossSum += rowLosses[batch];
            KernelGuard.RequireFinite(lossSum, "Softmax-cross-entropy loss sum");
        }
        return lossSum;
    }

    private static float EvaluateForwardRow<TStorage>(
        ReadOnlySpan<TStorage> logits,
        ReadOnlySpan<uint> classIndices,
        int batch,
        int outputWidth,
        Span<float> exponentials,
        Span<float> probability
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int rowOffset = checked(batch * outputWidth);
        ReadOnlySpan<TStorage> logitRow = logits.Slice(rowOffset, outputWidth);
        Span<float> probabilityRow = probability.Slice(rowOffset, outputWidth);
        SoftmaxRowMaximum rowMaximum = SimdSoftmaxExecution.FindFirstMaximum(logitRow);
        SoftmaxRowExponentials rowExponentials = SimdSoftmaxExecution.FillExponentialsAndSum(
            logitRow,
            rowMaximum,
            exponentials
        );
        SimdSoftmaxExecution.Normalize(exponentials, rowExponentials.Denominator, probabilityRow);
        int selectedClass = checked((int)classIndices[batch]);
        float selectedLogit = SimdFloatingStorage<TStorage>.Load(logitRow[selectedClass]);
        float rowLoss = ComputeCompensatedLog1p(rowExponentials.NonMaximumSum) + (rowMaximum.Maximum - selectedLogit);
        KernelGuard.RequireFinite(rowLoss, "Softmax-cross-entropy row loss");
        return rowLoss;
    }

    internal static FloatTensor Backward(
        FloatTensor softmaxProbability,
        UInt32Tensor classIndex,
        FloatTensor lossGradient,
        int maximumDegree = 0
    )
    {
        return Backward<float>(softmaxProbability, classIndex, lossGradient, maximumDegree);
    }

    internal static FloatTensor<TStorage> Backward<TStorage>(
        FloatTensor softmaxProbability,
        UInt32Tensor classIndex,
        FloatTensor lossGradient,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireShapes(softmaxProbability, classIndex);
        KernelGuard.RequireRank(lossGradient, 0, "Softmax-cross-entropy loss gradient");
        KernelGuard.RequireFinite(softmaxProbability, "Softmax probability");
        KernelGuard.RequireFinite(lossGradient, "Softmax-cross-entropy loss gradient");
        ValidateClassIndices(classIndex.Values, checked((uint)softmaxProbability.Shape[1]));
        int batchSize = checked((int)softmaxProbability.Shape[0]);
        int outputWidth = checked((int)softmaxProbability.Shape[1]);
        TStorage[] result = FloatTensor<TStorage>.Allocate(
            softmaxProbability.Shape,
            "Softmax-cross-entropy logits gradient"
        );
        float upstream = lossGradient.Values[0];
        if (ParallelRowExecution.EffectiveElementwiseDegree(batchSize, outputWidth, maximumDegree) <= 1)
        {
            for (int batch = 0; batch < batchSize; batch++)
            {
                int rowOffset = checked(batch * outputWidth);
                SimdSoftmaxExecution.CrossEntropyGradient(
                    softmaxProbability.Values.Slice(rowOffset, outputWidth),
                    checked((int)classIndex.Values[batch]),
                    batchSize,
                    upstream,
                    result.AsSpan(rowOffset, outputWidth)
                );
            }
        }
        else
        {
            BackwardParallel(
                softmaxProbability.BorrowMemory(),
                classIndex.BorrowMemory(),
                batchSize,
                outputWidth,
                upstream,
                result,
                maximumDegree
            );
        }

        return FloatTensor<TStorage>.TakeOwnership(
            result,
            softmaxProbability.Shape,
            "Softmax-cross-entropy logits gradient"
        );
    }

    private static void BackwardParallel<TStorage>(
        ReadOnlyMemory<float> probMemory,
        ReadOnlyMemory<uint> classMemory,
        int batchSize,
        int outputWidth,
        float upstream,
        TStorage[] result,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParallelRowExecution.ForEachElementwise(
            batchSize,
            outputWidth,
            batch =>
            {
                int rowOffset = checked(batch * outputWidth);
                SimdSoftmaxExecution.CrossEntropyGradient(
                    probMemory.Span.Slice(rowOffset, outputWidth),
                    checked((int)classMemory.Span[batch]),
                    batchSize,
                    upstream,
                    result.AsSpan(rowOffset, outputWidth)
                );
            },
            maximumDegree
        );
    }

    private static void RequireShapes<TStorage>(FloatTensor<TStorage> logits, UInt32Tensor classIndex)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireRank(logits, 2, "Softmax-cross-entropy logits");
        if (classIndex.Shape.Rank != 1)
        {
            throw new KernelException(
                KernelException.RankMismatch,
                "Softmax-cross-entropy class indices must have rank one."
            );
        }

        if (logits.Shape[0] != classIndex.Shape[0])
        {
            throw new KernelException(
                KernelException.DimensionMismatch,
                "Class-index length must equal the logits batch size."
            );
        }
    }

    /// <summary>
    /// Evaluates binary32 log(1 + x) for finite x &gt;= 0 via Kahan's Sterbenz-compensated identity:
    /// log1p(x) = x when fl(1 + x) == 1, log(1 + x) when x &gt;= 1, and log(s) * (x / (s - 1)) for s = fl(1 + x).
    /// Avoids .NET's Single.LogP1(x) fallback of MathF.Log(x + 1.0F), which cancels x &lt; 2^-24 to zero.
    /// </summary>
    private static float ComputeCompensatedLog1p(float nonMaximumSum)
    {
        float denominator = 1.0F + nonMaximumSum;
        if (denominator == 1.0F)
        {
            return nonMaximumSum;
        }

        if (nonMaximumSum >= 1.0F)
        {
            return MathF.Log(denominator);
        }

        return MathF.Log(denominator) * (nonMaximumSum / (denominator - 1.0F));
    }

    private static void ValidateClassIndices(ReadOnlySpan<uint> values, uint outputWidth)
    {
        foreach (uint value in values)
        {
            if (value >= outputWidth)
            {
                throw new KernelException(
                    KernelException.ClassIndexOutOfRange,
                    "Every class index must be less than the logits output width."
                );
            }
        }
    }
}

/// <summary>Scalar mean loss and fp32 probabilities produced by softmax cross entropy.</summary>
internal sealed record SoftmaxCrossEntropyForwardResult(FloatTensor Loss, FloatTensor SoftmaxProbability);
