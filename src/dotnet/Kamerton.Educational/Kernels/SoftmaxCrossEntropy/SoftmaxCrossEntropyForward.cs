using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Kernels.SoftmaxCrossEntropy;

/// <summary>Stable fp32 loss and probabilities retained for matching reverse evaluation.</summary>
internal sealed record SoftmaxCrossEntropyForwardResult(
    TensorView Loss,
    TensorView SoftmaxProbability,
    TensorView? PerSampleLosses = null
);

/// <summary>Row-max-stabilized softmax cross-entropy with a batch-mean fp32 loss.</summary>
internal static class SoftmaxCrossEntropyForward
{
    internal static SoftmaxCrossEntropyForwardResult Execute(
        TensorView logits,
        TensorView classIndex,
        ValidatedExecutionConfiguration executionConfiguration,
        bool capturePerSampleLosses = false
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireShapes(logits, classIndex);
        uint[] validatedClassIndices = NumericKernelTensor.CaptureClassIndices(logits, classIndex, "logits");
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                logits,
                validatedClassIndices,
                capturePerSampleLosses
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                logits,
                validatedClassIndices,
                capturePerSampleLosses
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static SoftmaxCrossEntropyForwardResult ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView logits,
        ReadOnlySpan<uint> validatedClassIndices,
        bool capturePerSampleLosses
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(logits, "Softmax-cross-entropy logits");
        ulong batchSize = logits.Shape[0];
        ulong outputWidth = logits.Shape[1];
        ReadOnlySpan<TStorage> logitsStorage = logits.GetReadOnlyStorage<TStorage>();
        float[] probability = NumericKernelTensor.Allocate<float>(logits.Shape.ElementCount, "Softmax probability");
        float[] rowExponentials = NumericKernelTensor.Allocate<float>(outputWidth, "Softmax row exponentials");
        float lossSum = 0.0F;
        float[]? rowLosses = capturePerSampleLosses
            ? NumericKernelTensor.Allocate<float>(batchSize, "Per-sample cross-entropy loss")
            : null;
        for (ulong row = 0; row < batchSize; row++)
        {
            RowMaximum rowMaximum = FindRowMaximum<TStorage, TStorageSemantics>(
                logits,
                logitsStorage,
                row,
                outputWidth
            );
            RowExponentials rowSummary = ComputeRowExponentials<TStorage, TStorageSemantics>(
                logits,
                logitsStorage,
                row,
                outputWidth,
                rowMaximum,
                rowExponentials
            );
            StoreRowProbability(probability, rowExponentials, row, outputWidth, rowSummary.Denominator);
            float selectedLogit = LoadLogit<TStorage, TStorageSemantics>(
                logits,
                logitsStorage,
                row,
                validatedClassIndices[checked((int)row)]
            );
            // Equation: L_row = log1p(sum_{c != c_max} exp(z_c - m)) + (m - z_y),
            // where m = max_j z_j at first index c_max and y = validatedClassIndices[row].
            float lossRow = Binary32Log1p(rowSummary.NonMaximumSum) + (rowMaximum.Maximum - selectedLogit);
            DataTypeOperations.ValidateFinite(lossRow, "Softmax-cross-entropy loss row");
            // Retain the existing stable row expression, independently of the scalar reduction below.
            rowLosses?[checked((int)row)] = Binary32KernelStorage.Store(lossRow, "Per-sample cross-entropy loss");

            lossSum += lossRow;
            DataTypeOperations.ValidateFinite(lossSum, "Softmax-cross-entropy loss sum");
        }

        // Equation: L = (1 / B) * sum_{row=0}^{B-1} L_row.
        float loss = lossSum / (float)batchSize;
        float storedLoss = Binary32KernelStorage.Store(loss, "Softmax-cross-entropy loss");
        return new SoftmaxCrossEntropyForwardResult(
            TensorView.AdmitContiguous([storedLoss], new TensorShape([]), ElementDType.Binary32),
            TensorView.AdmitContiguous(probability, logits.Shape, ElementDType.Binary32),
            rowLosses is null
                ? null
                : TensorView.AdmitContiguous(rowLosses, new TensorShape([batchSize]), ElementDType.Binary32)
        );
    }

    private static RowMaximum FindRowMaximum<TStorage, TStorageSemantics>(
        TensorView logits,
        ReadOnlySpan<TStorage> logitsStorage,
        ulong row,
        ulong outputWidth
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        float maximum = LoadLogit<TStorage, TStorageSemantics>(logits, logitsStorage, row, 0);
        ulong maximumColumn = 0;
        for (ulong column = 1; column < outputWidth; column++)
        {
            float value = LoadLogit<TStorage, TStorageSemantics>(logits, logitsStorage, row, column);
            if (value > maximum)
            {
                maximum = value;
                maximumColumn = column;
            }
        }

        return new RowMaximum(maximum, maximumColumn);
    }

    private static RowExponentials ComputeRowExponentials<TStorage, TStorageSemantics>(
        TensorView logits,
        ReadOnlySpan<TStorage> logitsStorage,
        ulong row,
        ulong outputWidth,
        RowMaximum rowMaximum,
        Span<float> rowExponentials
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        // Equations: e_c = exp(z_c - m), S_other = sum_{c != c_max} e_c, Z = 1 + S_other.
        // Only the first achieving index c_max is excluded from S_other; any later tied maximum adds 1.0F.
        float nonMaximumSum = 0.0F;
        for (ulong column = 0; column < outputWidth; column++)
        {
            float logit = LoadLogit<TStorage, TStorageSemantics>(logits, logitsStorage, row, column);
            float shifted = logit - rowMaximum.Maximum;
            DataTypeOperations.ValidateFinite(shifted, "Softmax shifted logit");
            float exponential = MathF.Exp(shifted);
            DataTypeOperations.ValidateFinite(exponential, "Softmax exponential");
            rowExponentials[checked((int)column)] = exponential;
            if (column != rowMaximum.MaximumColumn)
            {
                nonMaximumSum += exponential;
                DataTypeOperations.ValidateFinite(nonMaximumSum, "Softmax denominator");
            }
        }

        // Since every e_c >= 0 and finite, Z = 1.0F + S_other is >= 1.0F whenever finite.
        float denominator = 1.0F + nonMaximumSum;
        DataTypeOperations.ValidateFinite(denominator, "Softmax denominator");
        return new RowExponentials(denominator, nonMaximumSum);
    }

    /// <summary>
    /// Pure binary32 log(1 + x) for finite x >= 0 via Kahan's Sterbenz-compensated formula:
    /// log1p(x) = x when fl(1 + x) == 1, log(1 + x) when x >= 1, and log(s) * (x / (s - 1)) for s = fl(1 + x).
    /// Avoids .NET's default Single.LogP1(x) fallback of MathF.Log(x + 1.0F), which cancels small tails.
    /// </summary>
    private static float Binary32Log1p(float value)
    {
        float sum = 1.0F + value;
        if (sum == 1.0F)
        {
            return value;
        }

        return value >= 1.0F ? MathF.Log(sum) : MathF.Log(sum) * (value / (sum - 1.0F));
    }

    private readonly record struct RowMaximum(float Maximum, ulong MaximumColumn);

    private readonly record struct RowExponentials(float Denominator, float NonMaximumSum);

    private static void StoreRowProbability(
        Span<float> probability,
        ReadOnlySpan<float> rowExponentials,
        ulong row,
        ulong outputWidth,
        float denominator
    )
    {
        // Equation: p_c = e_c / Z = exp(z_c - m) / (1 + sum_{j != c_max} exp(z_j - m)).
        for (ulong column = 0; column < outputWidth; column++)
        {
            float value = rowExponentials[checked((int)column)] / denominator;
            // GRAPH-001: retain p in fp32 until (p - onehot) / batch; only its gradient stores bf16.
            probability[NumericKernelTensor.Index2D(row, column, outputWidth)] = Binary32KernelStorage.Store(
                value,
                "Softmax probability"
            );
        }
    }

    private static float LoadLogit<TStorage, TStorageSemantics>(
        TensorView logits,
        ReadOnlySpan<TStorage> logitsStorage,
        ulong row,
        ulong column
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        Span<ulong> indices = [row, column];
        return TStorageSemantics.Load(logitsStorage[logits.GetStorageIndex(indices)], "Softmax-cross-entropy logits");
    }

    private static void RequireShapes(TensorView logits, TensorView classIndex)
    {
        NumericKernelTensor.RequireRank(logits, 2, "Softmax-cross-entropy logits");
        NumericKernelTensor.RequireRank(classIndex, 1, "Softmax-cross-entropy class index");
        if (logits.Shape[0] != classIndex.Shape[0])
        {
            throw new OperatorException(
                OperatorException.DimensionMismatch,
                "Class-index length must equal the logits batch size."
            );
        }

        if (classIndex.ElementDType != ElementDType.Unsigned32)
        {
            throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Softmax-cross-entropy class indices must use uint32 storage."
            );
        }
    }
}
