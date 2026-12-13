using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Kernels.MeanSquaredError;

/// <summary>Mean-squared-error prediction gradient with compute-dtype round-out.</summary>
internal static class MeanSquaredErrorBackward
{
    internal static TensorView Execute(
        TensorView prediction,
        TensorView target,
        TensorView lossGradient,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        NumericKernelTensor.RequireMeanSquaredErrorInputs(prediction, target);
        float upstreamGradient = RequireLossGradient(lossGradient);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                prediction,
                target,
                upstreamGradient
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                prediction,
                target,
                upstreamGradient
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static TensorView ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView prediction,
        TensorView target,
        float upstreamGradient
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(prediction, "Mean-squared-error prediction");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(target, "Mean-squared-error target");
        ReadOnlySpan<TStorage> predictionStorage = prediction.GetReadOnlyStorage<TStorage>();
        ReadOnlySpan<TStorage> targetStorage = target.GetReadOnlyStorage<TStorage>();
        TStorage[] result = AllocateResult<TStorage>(prediction.Shape.ElementCount);
        Span<ulong> completeIndices = stackalloc ulong[8];
        Span<ulong> indices = completeIndices[..prediction.Shape.Rank];
        indices.Clear();
        float denominator = (float)prediction.Shape.ElementCount;
        for (int resultIndex = 0; resultIndex < result.Length; resultIndex++)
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
            float gradient = 2.0F * error / denominator;
            gradient *= upstreamGradient;
            result[resultIndex] = TStorageSemantics.Store(gradient, "Mean-squared-error prediction gradient");
            NumericKernelTensor.AdvanceLogicalIndex(prediction.Shape, indices);
        }

        return TensorView.AdmitContiguous(result, prediction.Shape, TStorageSemantics.ElementDType);
    }

    private static TStorage[] AllocateResult<TStorage>(ulong elementCount)
        where TStorage : unmanaged
    {
        try
        {
            return new TStorage[checked((int)elementCount)];
        }
        catch (Exception error) when (error is OverflowException or OutOfMemoryException)
        {
            throw new OperatorException(
                OperatorException.ElementCountOverflow,
                "Mean-squared-error gradient element count cannot be represented by this engine.",
                error
            );
        }
    }

    private static float RequireLossGradient(TensorView lossGradient)
    {
        ArgumentNullException.ThrowIfNull(lossGradient);
        if (lossGradient.Shape.Rank != 0)
        {
            throw new OperatorException(
                OperatorException.ShapeMismatch,
                "Mean-squared-error loss gradient must be a rank-zero scalar."
            );
        }

        if (lossGradient.ElementDType != ElementDType.Binary32)
        {
            throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Mean-squared-error loss gradient must use fp32 storage."
            );
        }

        float value = lossGradient.GetReadOnlyStorage<float>()[lossGradient.GetStorageIndex([])];
        DataTypeOperations.ValidateFinite(value, "Mean-squared-error loss gradient");
        return value;
    }
}
