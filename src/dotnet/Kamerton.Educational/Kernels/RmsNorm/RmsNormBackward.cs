using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Kernels.RmsNorm;

/// <summary>GRAPH-001 RMSNorm input and gain gradients.</summary>
internal sealed record RmsNormBackwardResult(TensorView InputGradient, TensorView NormalizationScaleGradient);

/// <summary>One pass's input views and their exact typed storage, bound once.</summary>
internal readonly ref struct RmsNormBackwardInputs<StorageElement>
    where StorageElement : unmanaged
{
    internal RmsNormBackwardInputs(TensorView residualStream, TensorView normalizationScale, TensorView resultGradient)
    {
        ResidualStream = residualStream;
        NormalizationScale = normalizationScale;
        ResultGradient = resultGradient;
        ResidualStorage = residualStream.GetReadOnlyStorage<StorageElement>();
        ScaleStorage = normalizationScale.GetReadOnlyStorage<StorageElement>();
        ResultGradientStorage = resultGradient.GetReadOnlyStorage<StorageElement>();
    }

    internal TensorView ResidualStream { get; }

    internal TensorView NormalizationScale { get; }

    internal TensorView ResultGradient { get; }

    internal ReadOnlySpan<StorageElement> ResidualStorage { get; }

    internal ReadOnlySpan<StorageElement> ScaleStorage { get; }

    internal ReadOnlySpan<StorageElement> ResultGradientStorage { get; }

    internal (float Gradient, float Scale, float Residual) LoadFeature<TStorageSemantics>(
        ReadOnlySpan<ulong> matrixIndex,
        ReadOnlySpan<ulong> scaleIndex
    )
        where TStorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        float gradient = TStorageSemantics.Load(
            ResultGradientStorage[ResultGradient.GetStorageIndex(matrixIndex)],
            "RMSNorm-backward result gradient"
        );
        float scale = TStorageSemantics.Load(
            ScaleStorage[NormalizationScale.GetStorageIndex(scaleIndex)],
            "RMSNorm-backward scale"
        );
        float residual = TStorageSemantics.Load(
            ResidualStorage[ResidualStream.GetStorageIndex(matrixIndex)],
            "RMSNorm-backward residual stream"
        );
        return (gradient, scale, residual);
    }
}

/// <summary>Fresh backward outputs; accumulation remains in ascending example order.</summary>
internal readonly record struct RmsNormBackwardOutputs<StorageElement>(
    StorageElement[] InputGradient,
    float[] ScaleGradient
)
    where StorageElement : unmanaged;

/// <summary>Names the retained statistic and reduction used for one example's gradient.</summary>
internal readonly record struct RmsNormBackwardRow(ulong BatchIndex, ulong Width, float Inverse, float Projection);

/// <summary>RMSNorm backward evaluation with a retained fp32 inverse-root statistic.</summary>
internal static class RmsNormBackward
{
    internal static RmsNormBackwardResult Execute(
        TensorView residualStream,
        TensorView normalizationScale,
        TensorView resultGradient,
        TensorView inverseRootMeanSquare,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireShapes(residualStream, normalizationScale, resultGradient, inverseRootMeanSquare);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                residualStream,
                normalizationScale,
                resultGradient,
                inverseRootMeanSquare
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                residualStream,
                normalizationScale,
                resultGradient,
                inverseRootMeanSquare
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static RmsNormBackwardResult ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView residualStream,
        TensorView normalizationScale,
        TensorView resultGradient,
        TensorView inverseRootMeanSquare
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(
            residualStream,
            "RMSNorm-backward residual stream"
        );
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(normalizationScale, "RMSNorm-backward scale");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(
            resultGradient,
            "RMSNorm-backward result gradient"
        );
        NumericKernelTensor.RequireStorage<float, Binary32KernelStorage>(
            inverseRootMeanSquare,
            "RMSNorm-backward inverse root mean square"
        );

        RmsNormBackwardInputs<TStorage> inputs = new(residualStream, normalizationScale, resultGradient);
        ReadOnlySpan<float> inverseStorage = inverseRootMeanSquare.GetReadOnlyStorage<float>();
        TStorage[] inputGradient = NumericKernelTensor.Allocate<TStorage>(
            residualStream.Shape.ElementCount,
            "RMSNorm-backward input gradient"
        );
        float[] scaleGradient = NumericKernelTensor.Allocate<float>(
            normalizationScale.Shape.ElementCount,
            "RMSNorm-backward scale gradient"
        );
        RmsNormBackwardOutputs<TStorage> outputs = new(inputGradient, scaleGradient);
        ulong batchSize = residualStream.Shape[0];
        ulong width = residualStream.Shape[1];
        Span<ulong> inverseIndex = stackalloc ulong[1];
        for (ulong batch = 0; batch < batchSize; batch++)
        {
            inverseIndex[0] = batch;
            float inverse = Binary32KernelStorage.Load(
                inverseStorage[inverseRootMeanSquare.GetStorageIndex(inverseIndex)],
                "RMSNorm-backward inverse root mean square"
            );
            float projection = ComputeProjection<TStorage, TStorageSemantics>(inputs, batch, width);
            RmsNormBackwardRow row = new(batch, width, inverse, projection);
            EvaluateRow<TStorage, TStorageSemantics>(inputs, outputs, row);
        }

        StoreScaleGradient(scaleGradient);
        return new RmsNormBackwardResult(
            TensorView.AdmitContiguous(inputGradient, residualStream.Shape, TStorageSemantics.ElementDType),
            TensorView.AdmitContiguous(scaleGradient, normalizationScale.Shape, ElementDType.Binary32)
        );
    }

    private static float ComputeProjection<TStorage, TStorageSemantics>(
        RmsNormBackwardInputs<TStorage> inputs,
        ulong batch,
        ulong width
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        Span<ulong> matrixIndex = stackalloc ulong[2];
        Span<ulong> scaleIndex = stackalloc ulong[1];
        matrixIndex[0] = batch;
        // GRAPH-001/NUMERICS-001: projection = mean(gradient * scale * residual).
        // Keep the ascending feature reduction and the existing multiplication association.
        float sum = 0.0F;
        for (ulong feature = 0; feature < width; feature++)
        {
            matrixIndex[1] = feature;
            scaleIndex[0] = feature;
            var (gradient, scale, residual) = inputs.LoadFeature<TStorageSemantics>(matrixIndex, scaleIndex);
            float scaledGradient = gradient * scale;
            sum += scaledGradient * residual;
        }

        float projection = sum / (float)width;
        DataTypeOperations.ValidateFinite(projection, "RMSNorm-backward projection");
        return projection;
    }

    private static void EvaluateRow<TStorage, TStorageSemantics>(
        RmsNormBackwardInputs<TStorage> inputs,
        RmsNormBackwardOutputs<TStorage> outputs,
        RmsNormBackwardRow row
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        Span<ulong> matrixIndex = stackalloc ulong[2];
        Span<ulong> scaleIndex = stackalloc ulong[1];
        matrixIndex[0] = row.BatchIndex;
        float inverseSquared = row.Inverse * row.Inverse;
        float inverseCubed = inverseSquared * row.Inverse;
        // GRAPH-001: dx = gradient * scale * inverse - residual * inverse^3 * projection;
        // dscale accumulates gradient * residual * inverse across examples before its FP32 store.
        for (ulong feature = 0; feature < row.Width; feature++)
        {
            matrixIndex[1] = feature;
            scaleIndex[0] = feature;
            var (gradient, scale, residual) = inputs.LoadFeature<TStorageSemantics>(matrixIndex, scaleIndex);
            float scaledGradient = gradient * scale;
            float projectedResidual = residual * inverseCubed;
            projectedResidual *= row.Projection;
            float inputValue = (scaledGradient * row.Inverse) - projectedResidual;
            outputs.InputGradient[NumericKernelTensor.Index2D(row.BatchIndex, feature, row.Width)] =
                TStorageSemantics.Store(inputValue, "RMSNorm-backward input gradient");

            float scaleContribution = gradient * residual;
            scaleContribution *= row.Inverse;
            outputs.ScaleGradient[checked((int)feature)] += scaleContribution;
        }
    }

    private static void RequireShapes(
        TensorView residualStream,
        TensorView normalizationScale,
        TensorView resultGradient,
        TensorView inverseRootMeanSquare
    )
    {
        NumericKernelTensor.RequireRank(residualStream, 2, "RMSNorm-backward residual stream");
        NumericKernelTensor.RequireRank(normalizationScale, 1, "RMSNorm-backward scale");
        NumericKernelTensor.RequireRank(resultGradient, 2, "RMSNorm-backward result gradient");
        NumericKernelTensor.RequireRank(inverseRootMeanSquare, 1, "RMSNorm-backward inverse root mean square");
        if (
            residualStream.Shape[0] != resultGradient.Shape[0]
            || residualStream.Shape[1] != resultGradient.Shape[1]
            || residualStream.Shape[1] != normalizationScale.Shape[0]
            || residualStream.Shape[0] != inverseRootMeanSquare.Shape[0]
        )
        {
            throw new OperatorException(
                OperatorException.DimensionMismatch,
                "RMSNorm-backward tensor dimensions differ."
            );
        }
    }

    private static void StoreScaleGradient(Span<float> scaleGradient)
    {
        for (int feature = 0; feature < scaleGradient.Length; feature++)
        {
            scaleGradient[feature] = Binary32KernelStorage.Store(
                scaleGradient[feature],
                "RMSNorm-backward scale gradient"
            );
        }
    }
}
