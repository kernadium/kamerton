using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels;

/// <summary>Gain-only RMSNorm with typed activation stores and fp32 statistics and gain gradients.</summary>
internal static class RmsNormKernel
{
    internal static RmsNormForwardResult<TStorage> Forward<TStorage>(
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> normalizationScale,
        double epsilon,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float computeEpsilon = RequireForwardOperands(residualStream, normalizationScale, epsilon);
        int batchSize = checked((int)residualStream.Shape[0]);
        int width = checked((int)residualStream.Shape[1]);
        TStorage[] normalized = FloatTensor<TStorage>.Allocate(residualStream.Shape, "RMSNorm result");
        TensorShape statisticShape = new([residualStream.Shape[0]]);
        float[] meanSquare = FloatTensor.Allocate(statisticShape, "RMSNorm mean-square cache");
        float[] inverse = FloatTensor.Allocate(statisticShape, "RMSNorm inverse-root cache");
        SimdRmsNormExecution.Forward(
            residualStream.BorrowMemory(),
            batchSize,
            width,
            normalizationScale.BorrowMemory(),
            computeEpsilon,
            normalized.AsMemory(),
            meanSquare.AsMemory(),
            inverse.AsMemory(),
            maximumDegree
        );
        return new RmsNormForwardResult<TStorage>(
            FloatTensor<TStorage>.TakeOwnership(normalized, residualStream.Shape, "RMSNorm result"),
            FloatTensor.TakeOwnership(meanSquare, statisticShape, "RMSNorm mean-square cache"),
            FloatTensor.TakeOwnership(inverse, statisticShape, "RMSNorm inverse-root cache")
        );
    }

    internal static void ForwardInto<TStorage>(
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> normalizationScale,
        double epsilon,
        RmsNormForwardDestination<TStorage> destination,
        int maximumDegree = 0,
        PreparedElementwiseRows<TStorage>? prepared = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float computeEpsilon = RequireForwardOperands(residualStream, normalizationScale, epsilon);
        int batchSize = checked((int)residualStream.Shape[0]);
        int width = checked((int)residualStream.Shape[1]);
        KernelGuard.RequireDestination(destination.Normalized.Length, checked(batchSize * width), "RMSNorm result");
        KernelGuard.RequireDestination(destination.MeanSquare.Length, batchSize, "RMSNorm mean-square cache");
        KernelGuard.RequireDestination(
            destination.InverseRootMeanSquare.Length,
            batchSize,
            "RMSNorm inverse-root cache"
        );
        if (prepared is not null && maximumDegree == 0)
        {
            prepared.RunRmsNorm(
                residualStream.BorrowMemory(),
                normalizationScale.BorrowMemory(),
                computeEpsilon,
                destination.Normalized,
                destination.MeanSquare,
                destination.InverseRootMeanSquare
            );
        }
        else
        {
            SimdRmsNormExecution.Forward(
                residualStream.BorrowMemory(),
                batchSize,
                width,
                normalizationScale.BorrowMemory(),
                computeEpsilon,
                destination.Normalized,
                destination.MeanSquare,
                destination.InverseRootMeanSquare,
                maximumDegree
            );
        }
        KernelGuard.RequireFinite<TStorage>(destination.Normalized.Span, "RMSNorm result");
        KernelGuard.RequireFinite(destination.MeanSquare.Span, "RMSNorm mean-square cache");
        KernelGuard.RequireFinite(destination.InverseRootMeanSquare.Span, "RMSNorm inverse-root cache");
    }

    internal static RmsNormBackwardResult<TStorage> Backward<TStorage>(
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> normalizationScale,
        FloatTensor inverseRootMeanSquare,
        FloatTensor<TStorage> resultGradient,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireBackwardShapes(residualStream, normalizationScale, inverseRootMeanSquare, resultGradient);
        KernelGuard.RequireFinite(residualStream, "RMSNorm-backward residual stream");
        KernelGuard.RequireFinite(normalizationScale, "RMSNorm-backward scale");
        KernelGuard.RequireFinite(inverseRootMeanSquare, "RMSNorm-backward inverse root");
        KernelGuard.RequireFinite(resultGradient, "RMSNorm-backward result gradient");
        int batchSize = checked((int)residualStream.Shape[0]);
        int width = checked((int)residualStream.Shape[1]);
        TStorage[] inputGradient = FloatTensor<TStorage>.Allocate(residualStream.Shape, "RMSNorm input gradient");
        float[] scaleGradient = FloatTensor.Allocate(normalizationScale.Shape, "RMSNorm scale gradient");
        SimdRmsNormExecution.Backward(
            residualStream.BorrowMemory(),
            batchSize,
            width,
            normalizationScale.BorrowMemory(),
            inverseRootMeanSquare.BorrowMemory(),
            resultGradient.BorrowMemory(),
            inputGradient.AsMemory(),
            scaleGradient.AsMemory(),
            maximumDegree
        );
        return new RmsNormBackwardResult<TStorage>(
            FloatTensor<TStorage>.TakeOwnership(inputGradient, residualStream.Shape, "RMSNorm input gradient"),
            FloatTensor.TakeOwnership(scaleGradient, normalizationScale.Shape, "RMSNorm scale gradient")
        );
    }

    private static void RequireShapes<TStorage>(
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> normalizationScale
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireRank(residualStream, 2, "RMSNorm residual stream");
        KernelGuard.RequireRank(normalizationScale, 1, "RMSNorm scale");
        if (residualStream.Shape[1] != normalizationScale.Shape[0])
        {
            throw new KernelException(
                KernelException.DimensionMismatch,
                "RMSNorm scale width must equal the residual-stream width."
            );
        }
    }

    private static void RequireBackwardShapes<TStorage>(
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> normalizationScale,
        FloatTensor inverseRootMeanSquare,
        FloatTensor<TStorage> resultGradient
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireShapes(residualStream, normalizationScale);
        KernelGuard.RequireRank(resultGradient, 2, "RMSNorm-backward result gradient");
        KernelGuard.RequireRank(inverseRootMeanSquare, 1, "RMSNorm-backward inverse root");
        if (residualStream.Shape != resultGradient.Shape || residualStream.Shape[0] != inverseRootMeanSquare.Shape[0])
        {
            throw new KernelException(
                KernelException.DimensionMismatch,
                "RMSNorm-backward cache and result-gradient dimensions must match."
            );
        }
    }

    private static float RequireForwardOperands<TStorage>(
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> normalizationScale,
        double epsilon
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireShapes(residualStream, normalizationScale);
        KernelGuard.RequireFinite(residualStream, "RMSNorm residual stream");
        KernelGuard.RequireFinite(normalizationScale, "RMSNorm scale");
        return RequireComputeEpsilon(epsilon);
    }

    private static float RequireComputeEpsilon(double epsilon)
    {
        float computeEpsilon = (float)epsilon;
        return double.IsFinite(epsilon) && epsilon > 0.0 && float.IsFinite(computeEpsilon) && computeEpsilon > 0.0F
            ? computeEpsilon
            : throw new KernelException(
                KernelException.InvalidEpsilon,
                "RMSNorm epsilon must be finite, positive, and representable in fp32."
            );
    }
}

/// <summary>Normalized result and exact fp32 statistics retained by RMSNorm forward.</summary>
internal sealed record RmsNormForwardResult<TStorage>(
    FloatTensor<TStorage> Normalized,
    FloatTensor MeanSquare,
    FloatTensor InverseRootMeanSquare
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;

/// <summary>Private reusable normalized storage and the same FP32 forward statistics.</summary>
internal readonly record struct RmsNormForwardDestination<TStorage>(
    Memory<TStorage> Normalized,
    Memory<float> MeanSquare,
    Memory<float> InverseRootMeanSquare
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;

/// <summary>Fresh compute-mode residual-stream and fp32 gain gradients.</summary>
internal sealed record RmsNormBackwardResult<TStorage>(
    FloatTensor<TStorage> InputGradient,
    FloatTensor NormalizationScaleGradient
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;
