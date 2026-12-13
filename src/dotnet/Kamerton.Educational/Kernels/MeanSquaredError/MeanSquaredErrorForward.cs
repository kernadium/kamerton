using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Kernels.MeanSquaredError;

/// <summary>All-element mean-squared error with a fresh fp32 scalar result.</summary>
internal static class MeanSquaredErrorForward
{
    internal static TensorView Execute(
        TensorView prediction,
        TensorView target,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        return ExecuteWithDiagnostics(prediction, target, executionConfiguration, capturePerSampleLosses: false).Loss;
    }

    internal static (TensorView Loss, TensorView? PerSampleLosses) ExecuteWithDiagnostics(
        TensorView prediction,
        TensorView target,
        ValidatedExecutionConfiguration executionConfiguration,
        bool capturePerSampleLosses
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        NumericKernelTensor.RequireMeanSquaredErrorInputs(prediction, target);
        if (capturePerSampleLosses)
        {
            NumericKernelTensor.RequireRank(prediction, 2, "Per-sample mean-squared-error prediction");
        }

        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                prediction,
                target,
                capturePerSampleLosses
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                prediction,
                target,
                capturePerSampleLosses
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static (TensorView Loss, TensorView? PerSampleLosses) ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView prediction,
        TensorView target,
        bool capturePerSampleLosses
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(prediction, "Mean-squared-error prediction");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(target, "Mean-squared-error target");
        ReadOnlySpan<TStorage> predictionStorage = prediction.GetReadOnlyStorage<TStorage>();
        ReadOnlySpan<TStorage> targetStorage = target.GetReadOnlyStorage<TStorage>();
        Span<ulong> completeIndices = stackalloc ulong[8];
        Span<ulong> indices = completeIndices[..prediction.Shape.Rank];
        indices.Clear();
        float squareSum = 0.0F;
        float rowSquareSum = 0.0F;
        float[]? rowLosses = capturePerSampleLosses
            ? NumericKernelTensor.Allocate<float>(prediction.Shape[0], "Per-sample mean-squared-error loss")
            : null;
        for (ulong element = 0; element < prediction.Shape.ElementCount; element++)
        {
            float predictionValue = TStorageSemantics.Load(
                predictionStorage[prediction.GetStorageIndex(indices)],
                "Mean-squared-error prediction"
            );
            float targetValue = TStorageSemantics.Load(
                targetStorage[target.GetStorageIndex(indices)],
                "Mean-squared-error target"
            );
            float error = predictionValue - targetValue;
            DataTypeOperations.ValidateFinite(error, "Mean-squared-error difference");
            float square = error * error;
            DataTypeOperations.ValidateFinite(square, "Mean-squared-error square");
            squareSum += square;
            DataTypeOperations.ValidateFinite(squareSum, "Mean-squared-error sum");
            if (rowLosses is not null)
            {
                // This separate row sum never feeds the original all-element scalar reduction.
                rowSquareSum += square;
                if (indices[1] + 1 == prediction.Shape[1])
                {
                    rowLosses[checked((int)indices[0])] = Binary32KernelStorage.Store(
                        rowSquareSum / (float)prediction.Shape[1],
                        "Per-sample mean-squared-error loss"
                    );
                    rowSquareSum = 0.0F;
                }
            }

            NumericKernelTensor.AdvanceLogicalIndex(prediction.Shape, indices);
        }

        float loss = squareSum / (float)prediction.Shape.ElementCount;
        float storedLoss = Binary32KernelStorage.Store(loss, "Mean-squared-error loss");
        TensorView scalar = TensorView.AdmitContiguous([storedLoss], new TensorShape([]), ElementDType.Binary32);
        return (
            scalar,
            rowLosses is null
                ? null
                : TensorView.AdmitContiguous(rowLosses, new TensorShape([prediction.Shape[0]]), ElementDType.Binary32)
        );
    }
}
