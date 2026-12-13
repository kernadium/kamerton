using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Kernels.RmsNorm;

/// <summary>GRAPH-001 RMSNorm output and the wide statistic retained for reverse evaluation.</summary>
internal sealed record RmsNormForwardResult(
    TensorView Normalized,
    TensorView MeanSquare,
    TensorView InverseRootMeanSquare
);

/// <summary>Gain-only RMSNorm with fp32 sequential statistics and one activation store.</summary>
internal static class RmsNormForward
{
    internal static RmsNormForwardResult Execute(
        TensorView residualStream,
        TensorView normalizationScale,
        double epsilon,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireShapes(residualStream, normalizationScale);
        float computeEpsilon = RequireComputeEpsilon(epsilon);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                residualStream,
                normalizationScale,
                computeEpsilon
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                residualStream,
                normalizationScale,
                computeEpsilon
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static RmsNormForwardResult ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView residualStream,
        TensorView normalizationScale,
        float epsilon
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(residualStream, "RMSNorm residual stream");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(normalizationScale, "RMSNorm scale");

        ulong rows = residualStream.Shape[0];
        ulong width = residualStream.Shape[1];
        ReadOnlySpan<TStorage> residualStorage = residualStream.GetReadOnlyStorage<TStorage>();
        ReadOnlySpan<TStorage> scaleStorage = normalizationScale.GetReadOnlyStorage<TStorage>();
        TStorage[] result = NumericKernelTensor.Allocate<TStorage>(residualStream.Shape.ElementCount, "RMSNorm result");
        float[] inverseRootMeanSquare = NumericKernelTensor.Allocate<float>(
            rows,
            "RMSNorm inverse-root-mean-square cache"
        );
        float[] meanSquare = NumericKernelTensor.Allocate<float>(rows, "RMSNorm mean-square cache");
        for (ulong row = 0; row < rows; row++)
        {
            (float mean, float inverse) = ComputeStatistics<TStorage, TStorageSemantics>(
                residualStream,
                residualStorage,
                row,
                width,
                epsilon
            );
            int statisticIndex = checked((int)row);
            meanSquare[statisticIndex] = mean;
            inverseRootMeanSquare[statisticIndex] = inverse;
            NormalizeRow<TStorage, TStorageSemantics>(
                residualStream,
                normalizationScale,
                residualStorage,
                scaleStorage,
                result,
                row,
                width,
                inverse
            );
        }

        return new RmsNormForwardResult(
            TensorView.AdmitContiguous(result, residualStream.Shape, TStorageSemantics.ElementDType),
            TensorView.AdmitContiguous(meanSquare, new TensorShape([rows]), ElementDType.Binary32),
            TensorView.AdmitContiguous(inverseRootMeanSquare, new TensorShape([rows]), ElementDType.Binary32)
        );
    }

    private static (float MeanSquare, float Inverse) ComputeStatistics<TStorage, TStorageSemantics>(
        TensorView residualStream,
        ReadOnlySpan<TStorage> residualStorage,
        ulong row,
        ulong width,
        float epsilon
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        Span<ulong> index = stackalloc ulong[2];
        index[0] = row;
        // GRAPH-001/NUMERICS-001: mean_square = sum(residual^2) / width;
        // inverse_root_mean_square = 1 / sqrt(mean_square + rms_epsilon).
        // Preserve ascending scalar accumulation and the retained FP32 statistics.
        float squareSum = 0.0F;
        for (ulong column = 0; column < width; column++)
        {
            index[1] = column;
            float value = TStorageSemantics.Load(
                residualStorage[residualStream.GetStorageIndex(index)],
                "RMSNorm residual stream"
            );
            squareSum += value * value;
        }

        DataTypeOperations.ValidateFinite(squareSum, "RMSNorm square sum");
        float meanSquare = squareSum / (float)width;
        float rootArgument = meanSquare + epsilon;
        DataTypeOperations.ValidateFinite(rootArgument, "RMSNorm root argument");
        float inverse = 1.0F / MathF.Sqrt(rootArgument);
        DataTypeOperations.ValidateFinite(inverse, "RMSNorm inverse root mean square");
        return (meanSquare, inverse);
    }

    private static void NormalizeRow<TStorage, TStorageSemantics>(
        TensorView residualStream,
        TensorView normalizationScale,
        ReadOnlySpan<TStorage> residualStorage,
        ReadOnlySpan<TStorage> scaleStorage,
        Span<TStorage> result,
        ulong row,
        ulong width,
        float inverse
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        Span<ulong> residualIndex = stackalloc ulong[2];
        Span<ulong> scaleIndex = stackalloc ulong[1];
        residualIndex[0] = row;
        for (ulong column = 0; column < width; column++)
        {
            residualIndex[1] = column;
            scaleIndex[0] = column;
            float residual = TStorageSemantics.Load(
                residualStorage[residualStream.GetStorageIndex(residualIndex)],
                "RMSNorm residual stream"
            );
            float scale = TStorageSemantics.Load(
                scaleStorage[normalizationScale.GetStorageIndex(scaleIndex)],
                "RMSNorm scale"
            );
            // GRAPH-001: normalized = residual * inverse_root_mean_square * normalization_scale.
            // The association and single final activation store stay unchanged.
            float normalized = residual * inverse;
            normalized *= scale;
            result[NumericKernelTensor.Index2D(row, column, width)] = TStorageSemantics.Store(
                normalized,
                "RMSNorm result"
            );
        }
    }

    private static void RequireShapes(TensorView residualStream, TensorView normalizationScale)
    {
        NumericKernelTensor.RequireRank(residualStream, 2, "RMSNorm residual stream");
        NumericKernelTensor.RequireRank(normalizationScale, 1, "RMSNorm scale");
        if (residualStream.Shape[1] != normalizationScale.Shape[0])
        {
            throw new OperatorException(
                OperatorException.DimensionMismatch,
                "RMSNorm scale width must equal the residual-stream width."
            );
        }
    }

    private static float RequireComputeEpsilon(double epsilon)
    {
        float computeEpsilon = (float)epsilon;
        return double.IsFinite(epsilon) && epsilon > 0.0 && float.IsFinite(computeEpsilon) && computeEpsilon > 0.0F
            ? computeEpsilon
            : throw new OperatorException(
                OperatorException.InvalidEpsilon,
                "RMSNorm epsilon must be finite, positive, and representable in fp32."
            );
    }
}
