using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Kernels.SoftmaxCrossEntropy;

/// <summary>Compute-dtype logits gradient from matching fp32 probabilities, without an early bf16 store.</summary>
internal static class SoftmaxCrossEntropyBackward
{
    internal static TensorView Execute(
        TensorView softmaxProbability,
        TensorView classIndex,
        TensorView lossGradient,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireShapes(softmaxProbability, classIndex, lossGradient);
        float upstreamGradient = LoadLossGradient(lossGradient);
        uint[] validatedClassIndices = NumericKernelTensor.CaptureClassIndices(
            softmaxProbability,
            classIndex,
            "probability"
        );
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                softmaxProbability,
                validatedClassIndices,
                upstreamGradient
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                softmaxProbability,
                validatedClassIndices,
                upstreamGradient
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static TensorView ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView softmaxProbability,
        ReadOnlySpan<uint> validatedClassIndices,
        float upstreamGradient
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<float, Binary32KernelStorage>(softmaxProbability, "Softmax probability");
        ulong batchSize = softmaxProbability.Shape[0];
        ulong outputWidth = softmaxProbability.Shape[1];
        ReadOnlySpan<float> probabilityStorage = softmaxProbability.GetReadOnlyStorage<float>();
        TStorage[] result = NumericKernelTensor.Allocate<TStorage>(
            softmaxProbability.Shape.ElementCount,
            "Softmax-cross-entropy logits gradient"
        );
        Span<ulong> indices = stackalloc ulong[2];
        for (ulong row = 0; row < batchSize; row++)
        {
            indices[0] = row;
            uint selectedClass = validatedClassIndices[checked((int)row)];
            for (ulong column = 0; column < outputWidth; column++)
            {
                indices[1] = column;
                float probability = Binary32KernelStorage.Load(
                    probabilityStorage[softmaxProbability.GetStorageIndex(indices)],
                    "Softmax probability"
                );
                float gradient = probability - (column == selectedClass ? 1.0F : 0.0F);
                gradient /= (float)batchSize;
                gradient *= upstreamGradient;
                result[NumericKernelTensor.Index2D(row, column, outputWidth)] = TStorageSemantics.Store(
                    gradient,
                    "Softmax-cross-entropy logits gradient"
                );
            }
        }

        return TensorView.AdmitContiguous(result, softmaxProbability.Shape, TStorageSemantics.ElementDType);
    }

    private static void RequireShapes(TensorView softmaxProbability, TensorView classIndex, TensorView lossGradient)
    {
        NumericKernelTensor.RequireRank(softmaxProbability, 2, "Softmax probability");
        NumericKernelTensor.RequireRank(classIndex, 1, "Softmax-cross-entropy class index");
        NumericKernelTensor.RequireRank(lossGradient, 0, "Softmax-cross-entropy loss gradient");
        if (softmaxProbability.Shape[0] != classIndex.Shape[0])
        {
            throw new OperatorException(
                OperatorException.DimensionMismatch,
                "Class-index length must equal the probability batch size."
            );
        }

        if (classIndex.ElementDType != ElementDType.Unsigned32 || lossGradient.ElementDType != ElementDType.Binary32)
        {
            throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Class indices must be uint32 and the loss gradient must be fp32."
            );
        }
    }

    private static float LoadLossGradient(TensorView lossGradient)
    {
        float value = lossGradient.GetReadOnlyStorage<float>()[lossGradient.GetStorageIndex([])];
        DataTypeOperations.ValidateFinite(value, "Softmax-cross-entropy loss gradient");
        return value;
    }
}
